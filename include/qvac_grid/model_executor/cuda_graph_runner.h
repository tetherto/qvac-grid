#pragma once

#include "qvac_grid/model_executor/decode_cuda_graph_types.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/cuda_graph_pool_lease.h"
#include "qvac_grid/model_executor/model_runner_output.h"

#include <functional>
#include <map>
#include <memory>
#include <vector>

namespace qvac_grid {

// A model supplies stable input buffers and forward work, not graph ownership
// or the capture/replay lifecycle. Padding and attention metadata remain in
// that model's adapter.
class AttentionBackend;

class CudaGraphModel {
 public:
  virtual ~CudaGraphModel() = default;
  virtual AttentionBackend* attention_backend() { return nullptr; }
  virtual ForwardBatch* attention_capture_batch() { return nullptr; }
  // Backends whose graph metadata reads static padded inputs use the bucket's
  // batch for replay too; other backends plan from the live request batch.
  virtual ForwardBatch& attention_replay_batch(ForwardBatch& batch) { return batch; }
  // The optional tensor keeps staging work alive across warmup/capture. It
  // is never captured itself unless the adapter explicitly copies it into a
  // stable input buffer. Most adapters can return an undefined tensor.
  virtual at::Tensor prepare_replay(ForwardBatch& batch) = 0;
  virtual void prepare_capture() = 0;
  virtual void restore_replay(ForwardBatch& batch,
                              const at::Tensor& staging) = 0;
  virtual at::Tensor forward() = 0;
  // Captured auxiliary output shares the bucket's lifetime. Ordinary decode
  // adapters need no hidden output.
  virtual at::Tensor hidden_states() const { return {}; }
  // Consume auxiliary graph outputs after replay (for example draft hidden
  // states). This hook never owns capture or launches a second model forward.
  virtual void finish_replay(ForwardBatch&) {}
  // The cross-rank barrier before each warmup. A coordinator driving all ranks
  // in one process needs no cross-process barrier.
  virtual void capture_barrier() {}
  // The runner warms the same forward twice, invoking backend cleanup after
  // each iteration. Backends can discard temporary schedules.
  virtual void after_warmup() {}
  // Optional model/backend registration scope around warmup and capture.
  // The runner still owns capture mode and the CUDA graph itself.
  virtual void with_capture_context(const std::function<void()>& capture) {
    capture();
  }
};

class CudaGraphBucket final {
 public:
  CudaGraphBucket(DecodeGraphKey key, std::vector<int> devices,
                  c10::MempoolId_t pool, std::unique_ptr<CudaGraphModel> model,
                  std::optional<DpAttentionConfig> dp_attention = std::nullopt,
                  std::int64_t custom_all_reduce_max_bytes = 0, std::int64_t compact_shards = 0);
  at::Tensor execute(ForwardBatch& batch, bool capture);
  // Startup capture: reserved inputs only, without a request replay.
  void capture();
  [[nodiscard]] std::size_t node_count() const;
  void synchronize() const;
  at::Tensor hidden_states(std::int64_t rows) const;

 private:
  const DecodeGraphKey key_;
  const bool dp_attention_;
  const std::int64_t compact_shards_;
  std::int64_t dp_slot_ = 0;
  const std::vector<int> devices_;
  // Destroy/synchronize the graph before releasing the model's static inputs.
  std::unique_ptr<CudaGraphModel> model_;
  MultiDeviceCudaGraph graph_;
};

// The ModelRunner dispatch contract. Backend-specific runners retain their
// static buffers and speculative companions behind this boundary.
class DecodeGraphRunner {
 public:
  virtual ~DecodeGraphRunner() = default;
  [[nodiscard]] virtual bool supports_idle_verify() const { return false; }
  virtual bool can_run_graph(const ForwardBatch& batch) const = 0;
  virtual std::int64_t pad_batch_size(std::int64_t raw_batch) const = 0;
  virtual std::int64_t replay_batch_size(const ForwardBatch& batch) const {
    return pad_batch_size(batch.batch_size);
  }
  virtual at::Tensor execute_unplanned(ForwardBatch& batch) = 0;
  virtual ModelRunnerOutput execute_prepared(ForwardBatch& batch) {
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = execute_unplanned(batch);
    output.can_run_graph = true;
    output.state_updated = true;
    return output;
  }
  virtual std::size_t node_count(const DecodeGraphKey& key) const = 0;
  virtual void capture(const DecodeGraphKey& key) = 0;
};

// Shared decode owner, including uniform speculative verify/draft blocks.
// Mode and per-request width are resolved before capture.
class CudaGraphRunner final : public DecodeGraphRunner {
 public:
  using BucketFactory = std::function<std::unique_ptr<CudaGraphBucket>(
      const DecodeGraphKey&, c10::MempoolId_t)>;

  CudaGraphRunner(std::vector<std::int64_t> batch_sizes,
                  c10::MempoolId_t pool, BucketFactory factory,
                  std::vector<int> devices,
                  ForwardMode forward_mode = ForwardMode::DECODE,
                  std::int64_t token_width = 1, bool dp_attention = false,
                  bool supports_idle_verify = false);
  ~CudaGraphRunner();
  [[nodiscard]] bool supports_idle_verify() const override { return supports_idle_verify_; }
  [[nodiscard]] bool can_run_graph(const ForwardBatch& batch) const;
  [[nodiscard]] DecodeGraphState state() const;
  [[nodiscard]] bool contains(const DecodeGraphKey& key) const;
  [[nodiscard]] std::size_t node_count(const DecodeGraphKey& key) const;
  [[nodiscard]] std::int64_t pad_batch_size(std::int64_t raw_batch) const;
  [[nodiscard]] std::int64_t replay_batch_size(const ForwardBatch&) const override;

  // Execute the scheduler's consensus plan, including its generation/key
  // checks. The caller must not reuse that plan after capture/invalidation.
  at::Tensor execute(ForwardBatch& batch);
  // Local startup/overlap execution selects the smallest fitting bucket.
  // Use a separate runner when its captures must not enter scheduler IPC.
  at::Tensor execute_unplanned(ForwardBatch& batch);
  ModelRunnerOutput execute_prepared(ForwardBatch& batch) override;
  void capture(const DecodeGraphKey& key);
  void capture_compact(const DecodeGraphKey& key, std::int64_t global_requests,
                       const BucketFactory& factory);
  void invalidate();
  void synchronize() const;

 private:
  struct KeyLess {
    bool operator()(const DecodeGraphKey& a, const DecodeGraphKey& b) const;
  };
  at::Tensor run(ForwardBatch& batch, const DecodeGraphKey& key, bool capture);

  ForwardMode forward_mode_;
  std::int64_t token_width_;
  bool dp_attention_;
  bool supports_idle_verify_;
  std::vector<std::int64_t> batch_sizes_;
  c10::MempoolId_t pool_;
  BucketFactory factory_;
  std::vector<int> devices_;
  // A bare graph_pool_handle is only an ID. Retain allocator ownership
  // across invalidate()/recapture, until after all graphs are destroyed.
  std::shared_ptr<CudaGraphPoolLease> pool_lease_;
  std::map<DecodeGraphKey, std::unique_ptr<CudaGraphBucket>, KeyLess> graphs_;
  using CompactGraphs = std::map<std::int64_t, std::unique_ptr<CudaGraphBucket>>;
  std::map<DecodeGraphKey, CompactGraphs, KeyLess> compact_graphs_;
  std::uint64_t generation_ = 0;
  std::uint64_t capture_count_ = 0;
  std::uint64_t replay_count_ = 0;
};

}  // namespace qvac_grid
