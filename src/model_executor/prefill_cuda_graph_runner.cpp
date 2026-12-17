#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/model_executor/forward_batch.h"

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <tuple>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {
double available_gib(int device) {
  const c10::cuda::CUDAGuard guard(device);
  std::size_t free = 0, total = 0;
  if (cudaMemGetInfo(&free, &total) != cudaSuccess) return -1.0;
  return static_cast<double>(free) / (1 << 30);
}
// Diagnostic (QVAC_GRID_PREFILL_GRAPH_TRACE): caching-allocator reserved and
// allocated bytes per device and pool (0,0 = ordinary allocations).
void log_allocator_pools(const char *tag, const std::vector<int> &devices) {
  const auto snapshot = c10::cuda::CUDACachingAllocator::snapshot({0, 0}, false);
  std::map<std::tuple<int, unsigned long long, unsigned long long>,
           std::array<double, 3>> totals;
  for (const auto &segment : snapshot.segments) {
    if (std::find(devices.begin(), devices.end(), segment.device) == devices.end())
      continue;
    auto &t = totals[{segment.device, segment.owner_private_pool_id.first,
                      segment.owner_private_pool_id.second}];
    t[0] += static_cast<double>(segment.total_size) / (1 << 30);
    t[1] += static_cast<double>(segment.allocated_size) / (1 << 30);
    t[2] += 1;
  }
  for (const auto &[key, t] : totals)
    std::fprintf(stderr, "prefill_graph allocator %s device=%d pool=(%llu,%llu) reserved=%.3f GiB allocated=%.3f GiB segments=%.0f\n",
                 tag, std::get<0>(key), std::get<1>(key), std::get<2>(key), t[0], t[1], t[2]);
}
}  // namespace

PrefillCudaGraphRunner::PrefillCudaGraphRunner(
    std::vector<std::int64_t> token_buckets, std::vector<int> devices,
    std::int64_t max_capture_tokens, bool supports_input_embeds,
    std::optional<DpAttentionConfig> dp_attention, std::optional<std::int64_t> max_batch_size)
    : buckets_(std::move(token_buckets)), devices_(std::move(devices)),
      max_capture_tokens_(max_capture_tokens), supports_input_embeds_(supports_input_embeds),
      dp_attention_(std::move(dp_attention)), max_batch_size_(max_batch_size) {
  if (max_batch_size_ && *max_batch_size_ <= 0)
    throw std::invalid_argument("prefill graph metadata batch limit must be positive");
  if (!buckets_.empty() &&
      (buckets_.front() <= 0 ||
       !std::is_sorted(buckets_.begin(), buckets_.end()) ||
       std::adjacent_find(buckets_.begin(), buckets_.end()) != buckets_.end() ||
       max_capture_tokens_ <= 0))
    throw std::invalid_argument(
        "prefill graph requires sorted unique positive buckets and capture capacity");
  auto unique = devices_;
  std::sort(unique.begin(), unique.end());
  if (!buckets_.empty() &&
      (unique.empty() || unique.front() < 0 ||
       std::adjacent_find(unique.begin(), unique.end()) != unique.end()))
    throw std::invalid_argument("prefill graph requires distinct CUDA devices");
}

void PrefillCudaGraphRunner::configure_breakable(
    c10::MempoolId_t pool, std::function<void()> barrier,
    std::shared_ptr<HiCacheGraphEvents> hicache_events,
    const LayerTransferBinding* hicache_pool) {
  if (started_ || breakable_ || buckets_.empty())
    throw std::logic_error("breakable prefill requires enabled unstarted runner, once");
  breakable_ = std::make_unique<BreakableCudaGraph>(devices_, std::move(barrier), pool);
  breakable_->register_hicache_graph_events(std::move(hicache_events));
  breakable_->register_hicache_pool(hicache_pool);
}

BreakableCudaGraph::Tensors PrefillCudaGraphRunner::run_breakable(
    const BreakableCudaGraph::Tensors& inputs, const BreakableCudaGraph::Work& work,
    const std::function<void(const std::function<void()>&)>& context) {
  if (!breakable_ || (!capturing_ && !ready_))
    throw std::logic_error("breakable prefill execution outside startup or ready runner");
  return breakable_->run(inputs, work, context, capturing_);
}

std::uint64_t PrefillCudaGraphRunner::breakable_replays() const noexcept {
  return breakable_ ? breakable_->replays() : 0;
}

void PrefillCudaGraphRunner::set_padded_replay_limit(std::int64_t tokens) {
  if (started_) throw std::logic_error("prefill graph replay limit set after capture began");
  if (tokens < 0) throw std::invalid_argument("prefill graph replay limit must not be negative");
  padded_replay_limit_ = tokens;
}

void PrefillCudaGraphRunner::capture(PrefillCudaGraphModel& model) {
  if (started_) throw std::logic_error("prefill graph startup capture was already attempted");
  started_ = true;
  if (buckets_.empty()) {
    ready_ = true;
    return;
  }
  // Log the capture's memory use; the trace adds it per bucket.
  const bool trace = std::getenv("QVAC_GRID_PREFILL_GRAPH_TRACE") != nullptr;
  const double before = available_gib(devices_.front());
  std::fprintf(stderr, "Capture prefill CUDA graph begin. buckets=%zu max=%lld avail mem=%.2f GB\n",
               buckets_.size(), static_cast<long long>(buckets_.back()), before);
  if (padded_replay_limit_ < buckets_.back())
    std::fprintf(stderr, "Prefill CUDA graph buckets above %lld tokens replay exact fills only "
                 "(the all-reduce is size-dependent above it)\n",
                 static_cast<long long>(padded_replay_limit_));
  if (trace) log_allocator_pools("begin", devices_);
  capturing_ = true;
  try {
    // Largest shapes first, one model capture context for its graph paths
    // (the segments also nest this guard).
    for (auto bucket = buckets_.rbegin(); bucket != buckets_.rend(); ++bucket) {
      const ModelCaptureMode capture_mode;
      if (trace)
        std::fprintf(stderr, "prefill_graph capture begin bucket=%lld avail mem=%.2f GB\n",
                     static_cast<long long>(*bucket), available_gib(devices_.front()));
      model.capture_prefill_shape(*bucket, std::min(*bucket, max_capture_tokens_));
      for (int device : devices_) {
        const c10::cuda::CUDAGuard guard(device);
        c10::cuda::getCurrentCUDAStream(device).synchronize();
      }
      captured_.push_back(*bucket);
      if (trace) {
        std::fprintf(stderr, "prefill_graph capture bucket=%lld avail mem=%.2f GB\n",
                     static_cast<long long>(*bucket), available_gib(devices_.front()));
        if (bucket == buckets_.rbegin()) log_allocator_pools("largest", devices_);
      }
    }
  } catch (...) {
    capturing_ = false;
    breakable_.reset();
    // Inspect the allocator after releasing partial runner-owned segments.
    // Diagnostics must never replace the original startup exception.
    if (trace) {
      try { log_allocator_pools("failed", devices_); } catch (...) {}
    }
    // A partial backend capture cannot be advertised or retried as ready.
    // Preserve the original failure even if scratch-state cleanup also fails.
    captured_.clear();
    try { model.finish_prefill_capture(); } catch (...) {}
    throw;
  }
  capturing_ = false;
  // Cleanup failure is a startup failure too, but do not invoke a failing
  // cleanup callback twice.
  try {
    model.finish_prefill_capture();
  } catch (...) {
    captured_.clear();
    breakable_.reset();
    throw;
  }
  const double after = available_gib(devices_.front());
  std::fprintf(stderr, "Capture prefill CUDA graph end. mem usage=%.2f GB, avail mem=%.2f GB\n",
               before - after, after);
  if (trace) log_allocator_pools("end", devices_);
  ready_ = true;
}

void PrefillCudaGraphRunner::prepare_capture_batch(
    ForwardBatch& batch, std::int64_t padded_tokens) const {
  if (!dp_attention_) return;
  if (padded_tokens <= 0 || batch.forward_mode != ForwardMode::EXTEND)
    throw std::invalid_argument("DP prefill capture requires a positive extend bucket");
  const auto width = dp_attention_->topology.attn_dp_size();
  batch.is_extend_in_batch = true;
  batch.global_num_tokens_cpu = std::vector<std::int64_t>(width, padded_tokens);
  batch.global_num_tokens_gpu = at::full({width}, padded_tokens,
                                       batch.input_ids.options().dtype(at::kLong));
  batch.global_num_tokens_for_logprob_gpu = batch.global_num_tokens_gpu;
  batch.global_dp_buffer_len = width * padded_tokens;
  // Prefill pads to MAX_LEN: the custom-allreduce SUM_LEN optimization is
  // decode-only.
  batch.dp_padding_mode = DpPaddingMode::MAX_LEN;
  batch.attn_tp_sequence_sharded = true;
  batch.dp_local_start_pos = at::Tensor{};
  batch.dp_local_num_tokens = at::Tensor{};
  (void)get_dp_local_info(batch, *dp_attention_);
}

bool PrefillCudaGraphRunner::can_replay_locally(const PrefillReplayQuery& query) const {
  if (buckets_.empty()) return false;
  if (max_batch_size_ && query.batch_size > *max_batch_size_) return false;
  // The breakable adapters require a packed prefill-only body.
  if (query.is_mixed && !query.packed_prefill) return false;
  if (query.input_embeds && !supports_input_embeds_) return false;
  if (query.replace_embeds || query.is_target_verify) return false;
  if (!query.num_tokens) return true;
  return padded_num_tokens(*query.num_tokens) > 0;
}

bool PrefillCudaGraphRunner::can_run_graph(const ForwardBatch& batch) const {
  if (!is_extend(batch.forward_mode, true) || is_split_prefill(batch.forward_mode)) return false;
  // DP: group verdict from the schedule-time MIN-reduced vote.
  if (batch.global_num_tokens_cpu && !batch.can_run_dp_prefill_cuda_graph) return false;
  // Check the synchronized table after MLP padding. Hybrid attention may have
  // converted an empty shard to a padded dummy extend already.
  if (batch.global_num_tokens_cpu && batch.global_num_tokens_cpu->size() > 1 &&
      std::find(batch.global_num_tokens_cpu->begin(), batch.global_num_tokens_cpu->end(), 0) !=
          batch.global_num_tokens_cpu->end()) return false;
  return can_replay_locally({
      .batch_size = batch.batch_size,
      .num_tokens = batch.input_ids.numel(),
      .input_embeds = batch.input_embeds.defined(),
      .replace_embeds = batch.replace_embeds.defined(),
      .is_target_verify = is_target_verify(batch.forward_mode),
      .is_mixed = is_mixed(batch.forward_mode),
      .packed_prefill = batch.num_prefill_reqs == batch.batch_size});
}

std::int64_t PrefillCudaGraphRunner::padded_num_tokens(
    std::int64_t num_tokens) const {
  if (buckets_.empty()) return 0;
  if (!ready_) throw std::logic_error("prefill graph replay before successful capture");
  return select_prefill_graph_bucket(buckets_, num_tokens, padded_replay_limit_);
}

std::int64_t select_prefill_graph_bucket(const std::vector<std::int64_t>& buckets,
                                         std::int64_t num_tokens,
                                         std::int64_t padded_replay_limit) {
  if (num_tokens <= 0) return 0;
  const auto bucket = std::lower_bound(buckets.begin(), buckets.end(), num_tokens);
  // The 2x padding limit, without overflowing signed integers.
  if (bucket == buckets.end() || *bucket - num_tokens > num_tokens) return 0;
  if (*bucket > padded_replay_limit && *bucket != num_tokens) return 0;
  return *bucket;
}

std::int64_t prefill_padded_replay_limit(std::int64_t size_invariant_bytes,
                                         std::int64_t row_bytes) {
  if (row_bytes <= 0) throw std::invalid_argument("all-reduce row bytes must be positive");
  if (size_invariant_bytes == std::numeric_limits<std::int64_t>::max()) return size_invariant_bytes;
  // The custom all-reduce takes 16-byte multiples only; other row widths
  // leave some token counts to NCCL, so no padded bucket is size-invariant.
  if (row_bytes % 16 != 0 || size_invariant_bytes <= 0) return 0;
  return size_invariant_bytes / row_bytes;
}

std::vector<std::int64_t> merge_prefill_size_class_boundaries(
    std::vector<std::int64_t> buckets, const std::vector<std::int64_t>& boundaries) {
  if (buckets.empty()) return buckets;
  const std::int64_t largest = *std::max_element(buckets.begin(), buckets.end());
  for (const std::int64_t boundary : boundaries)
    if (boundary > 0 && boundary <= largest) buckets.push_back(boundary);
  std::sort(buckets.begin(), buckets.end());
  buckets.erase(std::unique(buckets.begin(), buckets.end()), buckets.end());
  return buckets;
}

}  // namespace qvac_grid
