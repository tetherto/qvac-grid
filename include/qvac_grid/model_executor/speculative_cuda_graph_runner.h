#pragma once

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAStream.h>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
#include "qvac_grid/model_executor/decode_cuda_graph_types.h"
#include "qvac_grid/model_executor/graph_memory_pool.h"
#include "qvac_grid/model_executor/model_runner_output.h"

namespace qvac_grid {
class NcclGroup;
class CudaGraphPoolLease;
// Fixed model inputs and attention metadata, never a graph owner.
class SpeculativeGraphInput {
 public:
  virtual ~SpeculativeGraphInput() = default;
  virtual void prepare_capture() = 0;
  virtual at::Tensor forward() = 0;
  virtual void after_warmup() = 0;
  // Target replay boundary. Draft/extend adapters keep their existing typed
  // staging; target adapters opt into ModelRunner dispatch.
  virtual bool can_replay_target(const ForwardBatch&) const { return false; }
  virtual void prepare_target_replay(ForwardBatch&) {
    throw std::logic_error("graph adapter has no target replay contract");
  }
  virtual ModelRunnerOutput target_result(std::int64_t) {
    throw std::logic_error("graph adapter has no target result contract");
  }
};

// EAGLE's draft, target-verify and draft-extend captures share one pool:
// the process-global graph memory pool unless the caller passes its own.
// Adapters retain stable tensors and attention plans; this runner alone owns
// captures and their warmup/replay/release lifecycle.
class SpeculativeCudaGraphRunner final {
 public:
  enum class Phase { Draft, Verify, Extend };
  explicit SpeculativeCudaGraphRunner(int device, c10::MempoolId_t pool = {0, 0});
  [[nodiscard]] c10::MempoolId_t pool() const noexcept { return pool_; }
  ~SpeculativeCudaGraphRunner();
  // Owns the callback's value captures through graph teardown; references
  // must point into an owner that outlives this runner. Replay never calls it.
  void capture(Phase phase, std::int64_t batch_size,
               c10::cuda::CUDAStream stream, const std::function<void()>& forward);
  void capture(Phase, std::int64_t batch_size, const std::vector<int>& devices,
               std::shared_ptr<NcclGroup>, std::unique_ptr<SpeculativeGraphInput>,
               std::shared_ptr<NcclGroup> attention_tp_group = {});
  void replay(Phase phase, std::int64_t batch_size);
  void activate(Phase, std::int64_t);
  std::optional<std::int64_t> replay_bucket(Phase, std::int64_t live_batch,
                                            bool disable_padding = false) const;
  std::int64_t bucket(Phase, std::int64_t live_batch) const;
  bool empty(Phase) const;
  [[nodiscard]] std::optional<ModelRunnerOutput> forward_target(ForwardBatch&);
  SpeculativeGraphInput& input(Phase, std::int64_t);
  const at::Tensor& output(Phase, std::int64_t) const;
  std::size_t node_count(Phase, std::int64_t) const;
  [[nodiscard]] bool contains(Phase phase, std::int64_t batch_size) const;
  [[nodiscard]] DecodeGraphState state(Phase phase, std::int64_t token_width) const;
  // Adaptive speculation: one set of captures per speculative step count,
  // sharing the pool. Every call above addresses the selected variant;
  // variant 0 is the default set.
  void select_variant(std::int64_t variant);
  [[nodiscard]] std::int64_t variant() const noexcept { return variant_; }
 private:
  struct Capture;
  void lease_pool(const std::vector<int>& devices);
  // Declared before every graph owner: released after them.
  GraphMemoryPoolHandle global_pool_;
  c10::MempoolId_t pool_;
  int device_;
  std::vector<int> pool_devices_;
  std::shared_ptr<CudaGraphPoolLease> pool_lease_;
  std::map<std::pair<Phase, std::int64_t>, std::unique_ptr<Capture>> captures_;
  std::int64_t variant_ = 0;
  std::map<std::int64_t, std::map<std::pair<Phase, std::int64_t>, std::unique_ptr<Capture>>> parked_;
};

} // namespace qvac_grid
