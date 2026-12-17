#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/cuda_graph_warmup.h"

#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include <ATen/core/CachingHostAllocator.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace qvac_grid {
namespace {
bool valid_decode_capture(ForwardMode mode, std::int64_t width) {
  return (mode == ForwardMode::DECODE && width == 1) ||
         (mode == ForwardMode::TARGET_VERIFY && width > 0);
}
}  // namespace


CudaGraphBucket::CudaGraphBucket(DecodeGraphKey key, std::vector<int> devices,
                                 c10::MempoolId_t pool,
                                 std::unique_ptr<CudaGraphModel> model,
                                 std::optional<DpAttentionConfig> dp_attention,
                                 std::int64_t custom_max_bytes, std::int64_t compact_shards)
    : key_(key), dp_attention_(dp_attention.has_value()), compact_shards_(compact_shards), devices_(devices), model_(std::move(model)),
      graph_(std::move(devices), pool) {
  if (!valid_decode_capture(key_.forward_mode, key_.token_width) ||
      key_.batch_size <= 0 || !model_)
    throw std::invalid_argument("CUDA graph bucket requires decode or uniform target verify");
  if (dp_attention) {
    // Capture: every shard contributes the bucket's bs * num_tokens_per_bs
    // rows (DECODE width 1, a uniform TARGET_VERIFY block its width), logits
    // for every token.
    auto* batch = model_->attention_capture_batch();
    if (!batch || batch->batch_size != key.batch_size)
      throw std::invalid_argument("DP graph adapter requires its static ForwardBatch");
    batch->init_dp_graph_counts(*dp_attention, key.token_width, key.token_width, custom_max_bytes);
    if (compact_shards_ > 0) {
      dp_slot_ = dp_attention->topology.attn_dp_rank(dp_attention->tp_rank);
      batch->init_compact_verify_counts(*dp_attention, compact_shards_);
    }
  }
}

at::Tensor CudaGraphBucket::execute(ForwardBatch& batch, bool capture) {
  if (batch.batch_size < 0 || (!dp_attention_ && batch.batch_size == 0) ||
      batch.batch_size > key_.batch_size)
    throw std::invalid_argument("decode batch does not fit its CUDA graph");
  if (capture == graph_.captured())
    throw std::logic_error("CUDA graph capture/replay state disagrees with plan");

  std::optional<ForwardContextScope> context;
  auto* backend = model_->attention_backend();
  if (backend) context.emplace(ForwardContext{*backend});
  graph_.activate_streams();
  if (compact_shards_ > 0) {
    auto* fixed = model_->attention_capture_batch();
    fixed->stage_compact_verify_counts(batch, dp_slot_, compact_shards_ > 1);
  }
  if (backend) backend->init_forward_metadata_out_graph(model_->attention_replay_batch(batch));
  const at::Tensor staging = model_->prepare_replay(batch);
  if (capture) {
    // Only the adapter's reserved padding rows may be mutated by warmup.
    this->capture();
    graph_.activate_streams();
    model_->restore_replay(batch, staging);
    if (backend) backend->init_forward_metadata_out_graph(model_->attention_replay_batch(batch));
  }
  graph_.replay();
  const auto& logits = graph_.output();
  if (!logits.defined() || logits.dim() != 2 ||
      logits.size(0) != key_.batch_size * key_.token_width || logits.size(1) <= 0)
    throw std::logic_error("captured decode logits have an invalid shape");
  model_->finish_replay(batch);
  return logits.narrow(0, 0, batch.batch_size * key_.token_width);
}

void CudaGraphBucket::capture() {
  if (graph_.captured())
    throw std::logic_error("CUDA graph was already captured");
  auto* backend = model_->attention_backend();
  auto* batch = model_->attention_capture_batch();
  std::optional<ForwardContextScope> context;
  if (backend) {
    if (!batch) throw std::logic_error("attention graph capture requires a ForwardBatch");
    context.emplace(ForwardContext{*backend});
    backend->init_forward_metadata_out_graph(*batch, true);
  }
  const auto forward = [&] {
    if (backend) backend->init_forward_metadata_in_graph(*batch);
    return model_->forward();
  };
  model_->prepare_capture();
  const ModelCaptureMode capture_mode;
  model_->with_capture_context([this, &forward, backend] {
    // Warm the actual captured forward twice and reset backend state after each
    // warmup.
    run_cuda_graph_warmup(
        [this] {
          for (int device : devices_) {
            const c10::cuda::CUDAGuard guard(device);
            c10::cuda::device_synchronize();
          }
          graph_.activate_streams();
        },
        [this] { model_->capture_barrier(); },
        [&forward] { (void)forward(); },
        [this, backend] {
          model_->after_warmup();
          if (backend) backend->on_after_cuda_graph_warmup();
        });
    graph_.capture(forward);
  });
}

std::size_t CudaGraphBucket::node_count() const { return graph_.node_count(); }
void CudaGraphBucket::synchronize() const { graph_.synchronize(); }

at::Tensor CudaGraphBucket::hidden_states(std::int64_t rows) const {
  auto hidden = model_->hidden_states();
  if (!hidden.defined()) return {};
  if (hidden.dim() < 1 || hidden.size(0) != key_.batch_size * key_.token_width)
    throw std::logic_error("captured auxiliary hidden states have an invalid shape");
  return hidden.narrow(0, 0, rows);
}

CudaGraphRunner::CudaGraphRunner(std::vector<std::int64_t> batch_sizes,
                                 c10::MempoolId_t pool, BucketFactory factory,
                                 std::vector<int> devices, ForwardMode forward_mode,
                                 std::int64_t token_width, bool dp_attention, bool supports_idle_verify)
    : forward_mode_(forward_mode), token_width_(token_width), dp_attention_(dp_attention),
      supports_idle_verify_(supports_idle_verify), batch_sizes_(std::move(batch_sizes)), pool_(pool),
      factory_(std::move(factory)), devices_(std::move(devices)) {
  // Under attention DP both modes replay the bucket of the largest raw
  // request count across shards, on a positive MIN-reduced vote.
  if (!valid_decode_capture(forward_mode_, token_width_))
    throw std::invalid_argument("CUDA graph runner requires decode or uniform target verify");
  if (batch_sizes_.empty() || batch_sizes_.front() <= 0 ||
      !std::is_sorted(batch_sizes_.begin(), batch_sizes_.end()) ||
      std::adjacent_find(batch_sizes_.begin(), batch_sizes_.end()) !=
          batch_sizes_.end() || !factory_)
    throw std::invalid_argument("CUDA graph runner needs sorted unique positive buckets and a model adapter");
  auto unique_devices = devices_;
  std::sort(unique_devices.begin(), unique_devices.end());
  if (unique_devices.empty() || unique_devices.front() < 0 ||
      std::adjacent_find(unique_devices.begin(), unique_devices.end()) !=
          unique_devices.end() || pool_ == c10::MempoolId_t{0, 0})
    throw std::invalid_argument("CUDA graph runner needs distinct devices and a shared graph pool handle");
}

CudaGraphRunner::~CudaGraphRunner() = default;

bool CudaGraphRunner::KeyLess::operator()(const DecodeGraphKey& a,
                                         const DecodeGraphKey& b) const {
  return std::tie(a.forward_mode, a.token_width, a.batch_size, a.layer_range) <
         std::tie(b.forward_mode, b.token_width, b.batch_size, b.layer_range);
}

bool CudaGraphRunner::can_run_graph(const ForwardBatch& batch) const {
  // DP attention: an idle shard replays the decode bucket its peers chose.
  const bool dp_idle = dp_attention_ && is_idle(batch.forward_mode);
  if ((batch.forward_mode != forward_mode_ && !dp_idle) ||
      batch.decode_cuda_graph_token_width != token_width_ || batch.replace_embeds.defined() ||
      (dp_attention_ && !batch.can_run_decode_cuda_graph))
    return false;
  const auto padded = replay_batch_size(batch);
  return padded > 0 && contains({forward_mode_, token_width_, padded, batch.split_index});
}

DecodeGraphState CudaGraphRunner::state() const {
  DecodeGraphState result;
  result.generation = generation_;
  result.batch_sizes = batch_sizes_;
  result.capture_count = capture_count_;
  result.replay_count = replay_count_;
  result.captured_graphs.reserve(graphs_.size());
  for (const auto& [key, graph] : graphs_) {
    (void)graph;
    result.captured_graphs.push_back(key);
  }
  return result;
}

std::size_t CudaGraphRunner::node_count(const DecodeGraphKey& key) const {
  const auto found = graphs_.find(key);
  return found == graphs_.end() ? 0 : found->second->node_count();
}

bool CudaGraphRunner::contains(const DecodeGraphKey& key) const {
  return graphs_.contains(key);
}

std::int64_t CudaGraphRunner::pad_batch_size(std::int64_t raw_batch) const {
  return pad_decode_graph_batch(raw_batch, batch_sizes_);
}

std::int64_t CudaGraphRunner::replay_batch_size(const ForwardBatch& batch) const {
  if (!dp_attention_) return pad_batch_size(batch.batch_size);
  return pad_batch_size(batch.max_dp_batch_size());
}

at::Tensor CudaGraphRunner::execute(ForwardBatch& batch) {
  if (!batch.can_run_decode_cuda_graph ||
      batch.forward_mode != forward_mode_ ||
      batch.decode_cuda_graph_token_width != token_width_ || batch.batch_size <= 0 ||
      batch.decode_cuda_graph_bucket_size < batch.batch_size ||
      batch.decode_cuda_graph_generation != generation_ ||
      !std::binary_search(batch_sizes_.begin(), batch_sizes_.end(),
                          batch.decode_cuda_graph_bucket_size))
    throw std::logic_error("consensus decode graph plan disagrees with ModelRunner state");
  return run(batch, {batch.forward_mode, batch.decode_cuda_graph_token_width,
                     batch.decode_cuda_graph_bucket_size, batch.split_index},
             !batch.decode_cuda_graph_captured);
}

at::Tensor CudaGraphRunner::execute_unplanned(ForwardBatch& batch) {
  const bool dp_idle = dp_attention_ && is_idle(batch.forward_mode);
  const auto padded = replay_batch_size(batch);
  if ((batch.forward_mode != forward_mode_ && !dp_idle) ||
      batch.decode_cuda_graph_token_width != token_width_ || padded <= 0)
    throw std::invalid_argument("no configured decode CUDA graph bucket covers this batch");
  const DecodeGraphKey key{forward_mode_, token_width_, padded, batch.split_index};
  return run(batch, key, !graphs_.contains(key));
}

void CudaGraphRunner::capture(const DecodeGraphKey& key) {
  if (key.forward_mode != forward_mode_ || key.token_width != token_width_ ||
      !std::binary_search(batch_sizes_.begin(), batch_sizes_.end(), key.batch_size))
    throw std::invalid_argument("startup capture requires a configured decode bucket");
  if (graphs_.contains(key))
    throw std::logic_error("startup capture selected an existing key");
  auto graph = factory_(key, pool_);
  if (!graph) throw std::logic_error("CUDA graph adapter returned no bucket");
  if (!pool_lease_) pool_lease_ = lease_cuda_graph_pool(devices_, pool_);
  graph->capture();
  graphs_.emplace(key, std::move(graph));
  ++capture_count_;
  ++generation_;
}

void CudaGraphRunner::capture_compact(const DecodeGraphKey& key, std::int64_t global_requests,
                                     const BucketFactory& factory) {
  if (!graphs_.contains(key) || compact_graphs_[key].contains(global_requests))
    throw std::logic_error("compact verify capture requires a distinct global request count");
  auto graph = factory(key, pool_);
  graph->capture();
  compact_graphs_[key].emplace(global_requests, std::move(graph));
}

ModelRunnerOutput CudaGraphRunner::execute_prepared(ForwardBatch& batch) {
  if (!compact_graphs_.empty() && batch.original_global_num_tokens_cpu) {
    const auto& counts = *batch.original_global_num_tokens_cpu;
    // Keep an exact maximum local size and an exact global FFN size. A single
    // slot per local window may be live on any subset of the attention ranks.
    const DecodeGraphKey key{forward_mode_, token_width_, batch.max_dp_batch_size(), batch.split_index};
    const auto by_local = compact_graphs_.find(key);
    if (by_local != compact_graphs_.end()) {
      const auto total = std::accumulate(counts.begin(), counts.end(), std::int64_t{0});
      const auto by_total = by_local->second.find(total);
      if (by_total != by_local->second.end()) {
        auto& graph = *by_total->second;
        ModelRunnerOutput out;
        out.logits_output.next_token_logits = graph.execute(batch, false);
        out.logits_output.hidden_states = graph.hidden_states(batch.batch_size * token_width_);
        out.can_run_graph = out.state_updated = true;
        ++replay_count_;
        return out;
      }
    }
  }
  auto output = DecodeGraphRunner::execute_prepared(batch);
  const DecodeGraphKey key{forward_mode_, token_width_,
      replay_batch_size(batch), batch.split_index};
  output.logits_output.hidden_states = graphs_.at(key)->hidden_states(
      batch.batch_size * token_width_);
  return output;
}

at::Tensor CudaGraphRunner::run(ForwardBatch& batch, const DecodeGraphKey& key,
                               bool capture) {
  auto found = graphs_.find(key);
  if (capture) {
    if (found != graphs_.end())
      throw std::logic_error("decode graph capture plan selected an existing key");
    auto graph = factory_(key, pool_);
    if (!graph) throw std::logic_error("CUDA graph adapter returned no bucket");
    if (!pool_lease_) pool_lease_ = lease_cuda_graph_pool(devices_, pool_);
    // Publish only a successful capture, so failures cannot advertise a
    // graph as replayable in the scheduler's next state snapshot.
    at::Tensor logits = graph->execute(batch, true);
    graphs_.emplace(key, std::move(graph));
    ++capture_count_;
    ++generation_;
    ++replay_count_;
    return logits;
  }
  if (found == graphs_.end())
    throw std::logic_error("decode graph replay plan selected an uncaptured key");
  auto logits = found->second->execute(batch, false);
  ++replay_count_;
  return logits;
}

void CudaGraphRunner::invalidate() {
  compact_graphs_.clear();
  graphs_.clear();
  ++generation_;
}

void CudaGraphRunner::synchronize() const {
  for (const auto& [_, graph] : graphs_) graph->synchronize();
  for (const auto& [key, graphs] : compact_graphs_)
    for (const auto& [requests, graph] : graphs) graph->synchronize();
}

}  // namespace qvac_grid
