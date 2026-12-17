#pragma once
#include "qvac_grid/layers/moe/topk.h"
#include <memory>
#include <optional>

namespace qvac_grid {
struct MoeRunnerConfig {
  int64_t num_experts = 0, num_local_experts = 0, hidden_size = 0;
  int64_t intermediate_size_per_partition = 0, top_k = 0, layer_id = 0;
  int64_t num_fused_shared_experts = 0;
  int64_t routing_method_type = 0;
  std::string activation = "silu";
  bool is_gated = true, apply_router_weight_on_input = false;
  bool inplace = true, no_combine = false, silu_mul_keep_fp32 = false;
  std::optional<double> routed_scaling_factor;
  std::optional<double> swiglu_limit;
  // First global id of this rank's experts under expert parallelism.
  int64_t local_expert_offset = 0;
};
struct StandardDispatchOutput {
  at::Tensor hidden_states;
  TopKOutput topk_output;
  at::Tensor global_topk_ids;
  // Defined when the method gathers the local expert IDs itself
  // (FusedMoEMethodBase::maps_local_experts): topk_output then keeps the
  // global IDs, and this is the dispatcher's int32 global -> local table
  // with its trailing -1 entry.
  at::Tensor local_expert_table;
  // flashinfer_trtllm_deferred_finalize_context: the runner returns the
  // do_finalize=False triple instead of the finalized output.
  bool defer_finalize = false;
};
// A runner's output when defer_finalize is set, finalized later.
struct DeferredFinalizeOutput {
  at::Tensor gemm2_out, expert_weights, expanded_idx_to_permuted_idx;
  int64_t top_k = 0;
};
struct StandardCombineInput {
  at::Tensor hidden_states;
  std::optional<DeferredFinalizeOutput> deferred;
};
// Expert-parallel prefill: whether `route_slots` (tokens x top_k) leave more
// foreign rows than L2 holds at `element_bytes` per hidden value. A runner
// that sizes intermediates for every slot then runs its exact local routes
// eagerly inside a breakable prefill graph. The estimate needs no route
// count, and small buffers cost less to traverse than reading one back.
inline bool expert_parallel_packs_prefill(const MoeRunnerConfig& config, int64_t route_slots,
                                          int64_t element_bytes, int64_t l2_cache_bytes) {
  if (config.num_local_experts <= 0 || config.num_local_experts == config.num_experts) return false;
  const auto partitions = config.num_experts / config.num_local_experts;
  const auto foreign_slots = route_slots - route_slots / partitions;
  return foreign_slots > l2_cache_bytes / element_bytes / config.hidden_size;
}
struct MoeQuantInfo {
  virtual ~MoeQuantInfo() = default;
};
struct RunnerInput {
  virtual ~RunnerInput() = default;
};
struct RunnerOutput {
  virtual ~RunnerOutput() = default;
};
class MoeRunnerCore {
public:
  virtual ~MoeRunnerCore() = default;
  virtual std::string runner_backend() const = 0;
  virtual std::unique_ptr<RunnerOutput> run(const RunnerInput &,
                                            const MoeQuantInfo &) = 0;
};
// A fused path (Marlin/FlashInfer), or pre-permute/core/post-permute.
// Kernel adapters are installed by quant methods; absent backends fail at
// construction.
struct MoeRunnerFunctions {
  std::function<StandardCombineInput(const StandardDispatchOutput &,
                                     const MoeQuantInfo &,
                                     const MoeRunnerConfig &)>
      fused;
  std::function<std::unique_ptr<RunnerInput>(const StandardDispatchOutput &,
                                             const MoeQuantInfo &,
                                             const MoeRunnerConfig &)>
      pre_permute;
  std::function<StandardCombineInput(const RunnerOutput &, const MoeQuantInfo &,
                                     const MoeRunnerConfig &)>
      post_permute;
};
class MoeRunner {
public:
  MoeRunner(std::string backend, MoeRunnerConfig config,
            MoeRunnerFunctions functions = {},
            std::unique_ptr<MoeRunnerCore> core = {});
  StandardCombineInput run(const StandardDispatchOutput &,
                           const MoeQuantInfo &);
  const std::string &runner_backend() const { return backend_; }

private:
  std::string backend_;
  MoeRunnerConfig config_;
  MoeRunnerFunctions functions_;
  std::unique_ptr<MoeRunnerCore> core_;
};
} // namespace qvac_grid
