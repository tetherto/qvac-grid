#include "qvac_grid/distributed/symmetric_all_to_all.h"

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/distributed/symmetric_memory.h"

#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

// symm_mem.barrier's default: no timeout, as an NCCL collective waits for
// its peers.
constexpr std::size_t kNoTimeout = 0;
// The allocation's own signal pads; no other user shares them.
constexpr int kChannel = 0;
constexpr std::int64_t kGranularity = std::int64_t{2} << 20;
// The gather's pieces: small enough that each kernel batch of the
// multi-tensor copy spans every rank's block.
constexpr std::int64_t kPieceBytes = std::int64_t{4} << 20;

void check_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

}  // namespace

struct SymmetricAllToAll::Impl {
  explicit Impl(NcclGroup& owner) : group(owner) {}
  NcclGroup& group;
  std::shared_ptr<SymmetricMemoryGroup> symmetric;
  SymmetricMemoryGroup::Allocation allocation;
  std::int64_t capacity = 0;
};

SymmetricAllToAll::SymmetricAllToAll(NcclGroup& group)
    : impl_(std::make_unique<Impl>(group)) {
  if (!group.process_rank_mode() || group.world_size() < 2)
    throw std::invalid_argument(
        "symmetric all-to-all needs a process-rank group of at least two ranks");
  impl_->symmetric = group.symmetric_memory();
}

SymmetricAllToAll::~SymmetricAllToAll() {
  // This rank's staging copies and gathers may still be queued (the peers'
  // reads finished before its last closing barrier); the allocation returns
  // its memory to the driver at once.
  if (impl_ && impl_->capacity > 0) {
    const c10::cuda::CUDAGuard guard(
        static_cast<c10::DeviceIndex>(impl_->group.devices().front()));
    (void)cudaDeviceSynchronize();
  }
}

std::int64_t SymmetricAllToAll::capacity_bytes() const noexcept { return impl_->capacity; }

void SymmetricAllToAll::reserve(std::int64_t bytes) {
  if (bytes <= impl_->capacity) return;
  const int device = impl_->group.devices().front();
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  if (c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None)
    throw std::logic_error("symmetric all-to-all needs " + std::to_string(bytes) +
                           " staging bytes while capturing a CUDA graph; it holds " +
                           std::to_string(impl_->capacity));
  const auto rounded = (bytes + kGranularity - 1) / kGranularity * kGranularity;
  if (impl_->capacity > 0 && impl_->group.rank() == 0)
    std::cerr << "symmetric all-to-all: growing the staging buffer from " << impl_->capacity
              << " to " << rounded << " bytes\n";
  // The peers' reads of the previous buffer, which this rank's last closing
  // barrier waited for, must be done before it is freed.
  check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize(symmetric all-to-all)");
  impl_->allocation = {};
  impl_->capacity = 0;
  impl_->allocation = impl_->symmetric->empty({rounded}, at::kByte);
  if (impl_->allocation.handle->get_rank() != impl_->group.rank())
    throw std::runtime_error("symmetric all-to-all: symmetric memory group does not match its group");
  impl_->capacity = rounded;
}

at::Tensor SymmetricAllToAll::exchange(const at::Tensor& input,
                                       std::span<const std::int64_t> input_splits) {
  auto& group = impl_->group;
  const auto world = group.world_size();
  const auto rank = group.rank();
  if (!input.is_cuda() || input.dim() != 2 || !input.is_contiguous() ||
      input.get_device() != group.devices().front())
    throw std::invalid_argument(
        "symmetric all-to-all input must be a contiguous CUDA [rows, width] tensor on the "
        "group's device");
  if (static_cast<std::int64_t>(input_splits.size()) != world)
    throw std::invalid_argument("symmetric all-to-all needs one split per rank");
  std::vector<std::int64_t> offsets(world + 1, 0);
  std::int64_t largest = 0;
  for (std::int64_t peer = 0; peer < world; ++peer) {
    if (input_splits[peer] < 0)
      throw std::invalid_argument("symmetric all-to-all splits must be non-negative");
    offsets[peer + 1] = offsets[peer] + input_splits[peer];
    largest = std::max(largest, input_splits[peer]);
  }
  if (offsets[world] != input.size(0))
    throw std::invalid_argument("symmetric all-to-all splits do not match its input rows");
  const auto width = input.size(1);
  const auto dtype = input.scalar_type();
  const auto local = input_splits[rank];
  const auto total = offsets[world];
  auto output = at::empty({world * local, width}, input.options());
  if (largest == 0 || width == 0) return output;
  reserve(total * width * static_cast<std::int64_t>(input.element_size()));
  const c10::cuda::CUDAGuard guard(input.device());
  auto& handle = *impl_->allocation.handle;
  // The previous exchange's closing barrier: no rank still reads this
  // rank's staged rows.
  handle.get_buffer(static_cast<int>(rank), {total, width}, dtype, 0).copy_(input);
  // Every rank's rows are staged.
  handle.barrier(kChannel, kNoTimeout);
  if (local > 0) {
    // Splits are the same on every rank, so rank s's rows for this rank sit
    // at offsets[rank] of s's staged [total, width] rows. One multi-tensor
    // copy reads every rank's block over the peer mappings, instead of one
    // copy per peer. Its kernels take their tensors in list order, so the
    // blocks go in pieces, round robin over the ranks starting after this
    // one: the ranks read different buffers at once rather than all reading
    // rank 0's first.
    const auto row_bytes = width * static_cast<std::int64_t>(input.element_size());
    const auto piece = std::max<std::int64_t>(1, kPieceBytes / row_bytes);
    std::vector<at::Tensor> staged;
    staged.reserve(static_cast<std::size_t>(world));
    for (std::int64_t peer = 0; peer < world; ++peer)
      staged.push_back(handle.get_buffer(static_cast<int>(peer), {total, width}, dtype, 0));
    std::vector<at::Tensor> into, from;
    for (std::int64_t start = 0; start < local; start += piece) {
      const auto rows = std::min(piece, local - start);
      for (std::int64_t step = 1; step <= world; ++step) {
        const auto peer = (rank + step) % world;
        into.push_back(output.narrow(0, peer * local + start, rows));
        from.push_back(staged[static_cast<std::size_t>(peer)].narrow(0, offsets[rank] + start, rows));
      }
    }
    at::_foreach_copy_(into, from);
  }
  // Every rank has read its rows here; this rank may stage again, grow or
  // free the buffer.
  handle.barrier(kChannel, kNoTimeout);
  return output;
}

bool symmetric_peer_copies_available(const NcclGroup& group) {
  return group.process_rank_mode() && group.world_size() >= 2 &&
         group.custom_all_reduce() != nullptr;
}

struct SymmetricBarrier::Impl {
  int device = 0;
  SymmetricMemoryGroup::Allocation allocation;
};

SymmetricBarrier::SymmetricBarrier(NcclGroup& group) : impl_(std::make_unique<Impl>()) {
  if (!group.process_rank_mode() || group.world_size() < 2)
    throw std::invalid_argument("symmetric barrier needs a process-rank group of at least two ranks");
  impl_->device = group.devices().front();
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device));
  impl_->allocation = group.symmetric_memory()->empty({1}, at::kByte);
  if (impl_->allocation.handle->get_rank() != group.rank())
    throw std::runtime_error("symmetric barrier: symmetric memory group does not match its group");
}

SymmetricBarrier::~SymmetricBarrier() {
  // A queued barrier still signals through the allocation's pads.
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(impl_->device));
  (void)cudaDeviceSynchronize();
}

void SymmetricBarrier::wait() { impl_->allocation.handle->barrier(kChannel, kNoTimeout); }

}  // namespace qvac_grid
