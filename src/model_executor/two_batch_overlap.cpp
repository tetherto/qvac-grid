#include "qvac_grid/model_executor/two_batch_overlap.h"
#include "qvac_grid/distributed/nccl_group.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstdlib>
#include <numeric>

namespace qvac_grid {
std::int64_t tbo_split_tokens(std::span<const std::int32_t> lengths, double threshold) {
  const auto total = std::accumulate(lengths.begin(), lengths.end(), std::int64_t{0});
  std::int64_t prefix = 0, best = 0;
  for (std::size_t i = 1; i < lengths.size(); ++i) {
    prefix += lengths[i - 1];
    if (std::abs(total - 2 * prefix) > std::abs(total - 2 * best)) break;
    best = prefix;
  }
  if (std::min(best, total - best) >= threshold * total) return best;
  // Keep a sequence-boundary split if the first child would describe more
  // sequences than it has query tokens.
  const auto half = total / 2;
  prefix = 0;
  for (std::size_t i = 0; i < lengths.size(); ++i) {
    prefix += lengths[i];
    if (prefix > half) return static_cast<std::int64_t>(i + 1) <= half ? half : best;
  }
  return best;
}

TwoBatchOverlap::TwoBatchOverlap(NcclGroup& group, const std::vector<std::int64_t>& counts,
                                 const std::vector<std::int64_t>& first, int device)
    : group_(group), comm_(c10::cuda::getStreamFromPool(false, device)) {
  if (comm_ == c10::cuda::getCurrentCUDAStream(device))
    comm_ = c10::cuda::getStreamFromPool(false, device);
  if (counts.size() != first.size() || static_cast<std::int64_t>(counts.size()) != group.world_size())
    throw std::invalid_argument("two-batch split must specify both child sizes on every rank");
  sizes_[0] = first;
  for (std::size_t r = 0; r < counts.size(); ++r) {
    if (first[r] <= 0 || first[r] >= counts[r])
      throw std::invalid_argument("two-batch overlap needs two nonempty children per rank");
    sizes_[1].push_back(counts[r] - first[r]);
  }
  for (std::size_t i = 0; i < 2; ++i)
    totals_[i] = std::accumulate(sizes_[i].begin(), sizes_[i].end(), std::int64_t{0});
}

std::int64_t TwoBatchOverlap::first_rows() const { return sizes_[0][group_.rank()]; }

void TwoBatchOverlap::issue_gather(std::size_t child, const at::Tensor& local) {
  const auto rank = group_.rank();
  if (child != issued_ || child > 1)
    throw std::logic_error("two-batch gathers start in child order, once each");
  if (local.dim() != 2 || local.size(0) != sizes_[0][rank] + sizes_[1][rank])
    throw std::invalid_argument("two-batch MoE input does not match local rows");
  const auto compute = c10::cuda::getCurrentCUDAStream(local.get_device());
  const auto total = totals_[0] + totals_[1];
  // Allocate on the compute stream and join each layer's return before
  // either stream reuses the storage in the next layer.
  if (!hidden_.defined() || hidden_.size(1) != local.size(1) || hidden_.scalar_type() != local.scalar_type()) {
    hidden_ = at::empty({total, local.size(1)}, local.options());
    c10::cuda::CUDACachingAllocator::recordStream(hidden_.storage().data_ptr(), comm_);
  }
  auto& ready = child == 0 ? input_ready_ : second_ready_;
  ready.record(compute);
  c10::cuda::CUDAStreamGuard guard(comm_);
  ready.block(comm_);
  if (child == 0) c10::cuda::CUDACachingAllocator::recordStream(local.storage().data_ptr(), comm_);
  auto destination = hidden_.narrow(0, child == 0 ? 0 : totals_[0], totals_[child]);
  group_.all_gatherv(destination, local.narrow(0, child == 0 ? 0 : sizes_[0][rank], sizes_[child][rank]),
                     sizes_[child]);
  if (child == 0) first_gathered_.record(comm_);
  ++issued_;
}

at::Tensor TwoBatchOverlap::forward(const at::Tensor& local, const Transform& route,
    const Transform& shared, const RoutedExperts& routed, bool defer_second) {
  return forward_deferred(local, route, shared, [&](const at::Tensor& x, const at::Tensor& metadata) {
    return [partials = routed(x, metadata)](std::int64_t start, at::Tensor slot, const at::Tensor& shard) {
      at::add_out(slot, partials.narrow(0, start, slot.size(0)), shard);
      return slot;
    };
  }, defer_second);
}

at::Tensor TwoBatchOverlap::forward_deferred(const at::Tensor& local, const Transform& route,
    const Transform& shared, const DeferredExperts& routed, bool defer_second) {
  const auto rank = group_.rank();
  if (deferred_) throw std::logic_error("two-batch return of the previous layer is still in flight");
  if (local.dim() != 2 || local.size(0) != sizes_[0][rank] + sizes_[1][rank])
    throw std::invalid_argument("two-batch MoE input does not match local rows");
  const auto compute = c10::cuda::getCurrentCUDAStream(local.get_device());
  const auto total = totals_[0] + totals_[1];
  // Allocate on the compute stream and join each layer's return before
  // either stream reuses the storage in the next layer.
  auto workspace = [&](at::Tensor& buffer, const at::Tensor& source) {
    if (!buffer.defined() || buffer.size(1) != source.size(1) || buffer.scalar_type() != source.scalar_type()) {
      buffer = at::empty({total, source.size(1)}, source.options());
      c10::cuda::CUDACachingAllocator::recordStream(buffer.storage().data_ptr(), comm_);
    }
  };
  workspace(hidden_, local);
  auto output = at::empty_like(local);
  auto first = hidden_.narrow(0, 0, totals_[0]);
  auto second = hidden_.narrow(0, totals_[0], totals_[1]);
  if (issued_ == 0) {
    input_ready_.record(compute);
    c10::cuda::CUDAStreamGuard guard(comm_);
    input_ready_.block(comm_);
    c10::cuda::CUDACachingAllocator::recordStream(local.storage().data_ptr(), comm_);
    c10::cuda::CUDACachingAllocator::recordStream(output.storage().data_ptr(), comm_);
    group_.all_gatherv(first, local.narrow(0, 0, sizes_[0][rank]), sizes_[0]);
    first_gathered_.record(comm_);
    group_.all_gatherv(second, local.narrow(0, sizes_[0][rank], sizes_[1][rank]), sizes_[1]);
  } else {
    if (issued_ == 1) issue_gather(1, local);
    c10::cuda::CUDACachingAllocator::recordStream(output.storage().data_ptr(), comm_);
  }
  issued_ = 0;

  auto metadata = route(local);
  if (metadata.dim() != 2 || metadata.size(0) != local.size(0) || !metadata.is_contiguous() ||
      metadata.device() != local.device())
    throw std::invalid_argument("two-batch route metadata requires a contiguous row for each local token");
  workspace(routes_, metadata);
  routes_ready_.record(compute);
  {
    c10::cuda::CUDAStreamGuard guard(comm_);
    routes_ready_.block(comm_);
    c10::cuda::CUDACachingAllocator::recordStream(metadata.storage().data_ptr(), comm_);
    auto first_routes = routes_.narrow(0, 0, totals_[0]);
    auto second_routes = routes_.narrow(0, totals_[0], totals_[1]);
    group_.all_gatherv(first_routes,
        metadata.narrow(0, 0, sizes_[0][rank]), sizes_[0]);
    group_.all_gatherv(second_routes,
        metadata.narrow(0, sizes_[0][rank], sizes_[1][rank]), sizes_[1]);
    gathered_.record(comm_);
  }
  first_gathered_.block(compute);
  auto first_shared = shared(first);
  gathered_.block(compute);
  auto finalize = routed(hidden_, routes_);
  // Add in the original BF16 order. NCCL owns the first slice while the
  // compute stream produces the second child's shared expert and sum.
  auto finish_child = [&](std::size_t child, at::Tensor slot, const at::Tensor& shared_out) {
    const auto start = child == 0 ? 0 : totals_[0];
    auto send = finalize(start, slot, shared_out);
    if (!send.is_same(slot))
      c10::cuda::CUDACachingAllocator::recordStream(send.storage().data_ptr(), comm_);
    computed_.record(compute);
    c10::cuda::CUDAStreamGuard guard(comm_);
    computed_.block(comm_);
    auto destination = output.narrow(0, child == 0 ? 0 : sizes_[0][rank], sizes_[child][rank]);
    const auto& sizes = sizes_[child];
    if (std::all_of(sizes.begin(), sizes.end(), [&](auto n) { return n == sizes.front(); }))
      group_.reduce_scatter_tensor(destination, send);
    else
      group_.reduce_scatterv(destination, send, sizes);
    returned_[child].record(comm_);
  };
  finish_child(0, first, first_shared);
  first_shared = at::Tensor{};
  finish_child(1, second, shared(second));
  if (defer_second) {
    returned_[0].block(compute);
    deferred_ = true;
    return output;
  }
  finished_.record(comm_);
  finished_.block(compute);
  return output;
}

void TwoBatchOverlap::join_second_early() {
  join_second();
  joined_early_ = true;
}

void TwoBatchOverlap::join_second() {
  if (joined_early_ && !deferred_) { joined_early_ = false; return; }
  if (!deferred_) throw std::logic_error("no two-batch return is in flight");
  returned_[1].block(c10::cuda::getCurrentCUDAStream(comm_.device_index()));
  deferred_ = false;
}
}  // namespace qvac_grid
