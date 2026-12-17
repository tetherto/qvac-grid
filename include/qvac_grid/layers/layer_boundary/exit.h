#pragma once

#include "qvac_grid/layers/layer_boundary/contracts.h"
#include "qvac_grid/layers/layer_boundary/residual.h"

namespace qvac_grid::layer_boundary {
enum class StageKind { ATTENTION, FFN };
struct StagePlan;
struct StagePath;
struct SumImplementation {
  std::function<at::Tensor(at::Tensor, ForwardBatch&)> run;
  std::function<bool(ForwardBatch&)> can_defer;
};
struct OutputContract {
  Layout layout;
  std::optional<SumGroup> group;
  bool always_partial = false, may_defer_to_next = false;
  bool may_reduce_scatter = false, may_reduce_scatterv = false;
  Update update = plain_add();
  TensorTransform transform;
  bool in_token_order = false;
  std::optional<SumImplementation> sum_impl;
};
struct ExitFacts {
  bool writes_residual = false, may_defer_sum = false, defers_mixer_sum = false;
  bool sum_in_reduce_scatter = false;
  std::optional<SumGroup> sum_left_to_next_input;
  bool reduce_scatterv = false, single_sum = false, fused_consumer_sum = false;
};
// Fixed worker/backend facts consumed once while binding a path. These are
// runtime-context queries, not new server flags or model-specific policy.
struct ExitConfig {
  int tp_size = 1, moe_ep_size = 1, moe_tp_size = 1;
  bool dp_attention = false, moe_cp_allgather = false, merge_post_experts = false;
  bool eagle = false, post_experts_single_sum = false, use_reduce_scatterv = false;
  bool enable_lora = false, shared_expert_tp1 = false, moe_a2a_none = true;
  bool quant_communications = false, post_experts_group_is_tp = false;
};
ExitFacts exit_facts(StageKind, const StagePlan&, BatchVariant, const StagePath&, const ExitConfig&);

// Existing collective and fusion backends are borrowed by the plan. DP combine
// eligibility is evaluated for each batch; its chosen action is retained by the
// invocation. Empty hooks are absent capabilities, never slower fallbacks.
enum class ExitDpStep { SCATTER, REDUCE_SCATTER, REDUCE_SCATTERV };
bool is_partitioned_prefill(const ForwardBatch&);
struct ExitRuntime {
  using Predicate = std::function<bool(ForwardBatch&)>;
  std::function<std::shared_ptr<NcclGroup>(SumGroup)> resolve;
  std::function<at::Tensor(at::Tensor, SumGroup, ForwardBatch&, bool)> sum_output;
  std::function<at::Tensor(ExitDpStep, at::Tensor, ForwardBatch&)> to_dp_local;
  std::function<at::Tensor(std::shared_ptr<NcclGroup>, at::Tensor, ForwardBatch&)> all_reduce_to_dp_local;
  Predicate can_use_dp_reduce_scatter, can_use_dp_reduce_scatterv, ffn_has_tokens;
  Predicate prefer_dp_reduce_scatter;
  Predicate flashinfer_ar_fusion_applies, aiter_ar_fusion_applies;
};
struct ExitFusions {
  ExitRuntime::Predicate can_defer_finalize, can_defer_all_reduce;
};
struct ExitDecision {
  bool defer_moe_finalize = false, sum_in_reduce_scatter = false;
  std::function<std::pair<ProducerOutput, at::Tensor>(at::Tensor, at::Tensor)> complete;
};
class MixerExit;
class FfnExit;
class ExitPolicy {
 public:
  explicit ExitPolicy(const StagePlan& plan) : plan(plan) {}
  const StagePlan& plan;
  LayerOutput complete_now(at::Tensor, ResidualStream&, ForwardBatch&,
                           bool already_reduced = false, const std::any& context = {}) const;
  static LayerOutput record_output(ProducerOutput, at::Tensor, ResidualStream&, Update,
                                   std::optional<DeclaredSum> = {});
  ExitDecision decide(ForwardBatch&, const StagePath&, Update) const;
  std::pair<at::Tensor, at::Tensor> complete_output(at::Tensor, at::Tensor,
      ForwardBatch&, std::optional<ExitDpStep>, const StagePath&, bool owes_sum, Update) const;
  bool batch_allows_deferred_sum(ForwardBatch&, const ExitFacts&) const;
  DeclaredSum declared_sum(SumGroup) const;
};
class MixerExit {
 public:
  MixerExit(const ExitPolicy&, ForwardBatch&, const std::any& context = {});
  LayerOutput finish(at::Tensor);
 private:
  ExitPolicy boundary_;
  ForwardBatch& batch_;
  std::shared_ptr<ResidualStream> stream_;
  Update update_;
  std::optional<SumGroup> group_, declared_;
  bool defers_;
};
class FfnExit {
 public:
  FfnExit(const ExitPolicy&, ForwardBatch&, const std::any& context = {});
  bool defer_moe_finalize;
  // Runs the body with the forward's defer_moe_finalize flag scoped to it.
  void run(const std::function<void(FfnExit&)>&);
  LayerOutput finish(ProducerOutput);
 private:
  ForwardBatch& batch_;
  std::shared_ptr<ResidualStream> stream_;
  Update update_;
  std::optional<DeclaredSum> declared_;
  ExitDecision decision_;
};
}  // namespace qvac_grid::layer_boundary
