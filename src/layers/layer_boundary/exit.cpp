#include "qvac_grid/layers/layer_boundary/stage.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <algorithm>

namespace qvac_grid::layer_boundary {
namespace {
bool sum_deferral_allowed(const OutputContract& output, BatchVariant variant,
                          const ExitConfig& c) {
  if ((variant != BatchVariant::ORDINARY && c.moe_cp_allgather) || !output.group) return false;
  if (c.moe_ep_size > 1 && c.moe_tp_size > 1 && !c.merge_post_experts) return false;
  if (c.dp_attention && c.eagle) return false;
  return variant != BatchVariant::INPUT_SCATTERED;
}
bool accepts(const ExitRuntime::Predicate& predicate, ForwardBatch& batch) {
  return predicate && predicate(batch);
}
}
bool is_partitioned_prefill(const ForwardBatch& batch) {
  // Every rank must choose the same collective, including idle participants.
  if (!batch.is_extend_in_batch) return false;
  if (batch.dp_padding_mode == DpPaddingMode::MAX_LEN) return true;
  // A packed buffer with a single destination has no row partition to exchange.
  const auto& counts = batch.global_num_tokens_padded_cpu;
  return counts && std::count_if(counts->begin(), counts->end(),
                                 [](auto n) { return n > 0; }) > 1;
}
ExitFacts exit_facts(StageKind kind, const StagePlan& plan, BatchVariant variant,
                     const StagePath& path, const ExitConfig& c) {
  ExitFacts facts;
  if (plan.finishes_directly) return facts;
  const auto& output = path.output;
  const bool scattered = variant == BatchVariant::INPUT_SCATTERED;
  if (kind == StageKind::ATTENTION) {
    facts.defers_mixer_sum = output.may_defer_to_next && c.tp_size > 1 &&
        !c.dp_attention && sum_deferral_allowed(output, variant, c);
    return facts;
  }
  facts.sum_in_reduce_scatter = output.may_reduce_scatter &&
      (path.output_move_completes_sum || (scattered && !plan.terminal));
  facts.may_defer_sum = c.tp_size > 1 && (!plan.terminal || output.may_defer_to_next) &&
      sum_deferral_allowed(output, variant, c) &&
      (!c.dp_attention || (path.returns_over_dp && !output.update->applied_at_exit));
  facts.single_sum = facts.may_defer_sum && c.post_experts_single_sum;
  if (facts.sum_in_reduce_scatter && !path.returns_over_dp && !path.output_move_completes_sum)
    facts.sum_left_to_next_input = SumGroup::TP;
  facts.reduce_scatterv = path.returns_over_dp && c.use_reduce_scatterv && output.may_reduce_scatterv;
  facts.fused_consumer_sum = facts.may_defer_sum && !facts.single_sum &&
      (c.enable_lora || c.shared_expert_tp1) && c.moe_a2a_none &&
      !c.quant_communications && c.post_experts_group_is_tp;
  return facts;
}
DeclaredSum ExitPolicy::declared_sum(SumGroup group) const {
  return {plan.runtime.resolve(group), {}, group};
}
LayerOutput ExitPolicy::record_output(ProducerOutput hidden, at::Tensor residual,
    ResidualStream& stream, Update update, std::optional<DeclaredSum> declared) {
  stream.residual = std::move(residual);
  if (update->applied_at_exit) return stream.write(std::get<at::Tensor>(hidden));
  return stream.record(std::move(hidden), std::move(update), std::move(declared));
}
std::pair<at::Tensor, at::Tensor> ExitPolicy::complete_output(at::Tensor hidden,
    at::Tensor residual, ForwardBatch& batch, std::optional<ExitDpStep> dp_step,
    const StagePath& path, bool owes_sum, Update update) const {
  if (owes_sum && path.output.sum_impl) {
    if (path.output_move_completes_sum || dp_step)
      throw std::logic_error("custom output sums require their declared token rows");
    hidden = path.output.sum_impl->run(hidden, batch);
  } else if (owes_sum) {
    hidden = plan.runtime.sum_output(hidden, *path.output.group, batch,
                                     path.output.update->quantized_sum);
  }
  if (path.output.transform) hidden = path.output.transform(hidden);
  if (path.returns_over_dp)
    hidden = plan.runtime.to_dp_local(dp_step.value_or(ExitDpStep::SCATTER), hidden, batch);
  else {
    if (!path.output_move) throw std::logic_error("stage output move is not bound");
    std::tie(hidden, residual) = path.output_move(hidden, residual, batch);
  }
  if (!update) update = bind_update(path.output.update, batch);
  if (residual.defined() && (update->applied_at_exit || path.writes_at_handoff)) {
    hidden = update->update(hidden, residual);
    residual = at::Tensor{};
  }
  return {hidden, residual};
}
LayerOutput ExitPolicy::complete_now(at::Tensor hidden, ResidualStream& stream,
    ForwardBatch& batch, bool already_reduced, const std::any& context) const {
  const auto& path = plan.path_for(batch);
  const auto update = bind_update(path.output.update, batch, context);
  if (already_reduced && path.output_move_completes_sum)
    throw std::invalid_argument("already-reduced output cannot use a reduce-scatter move");
  auto [value, residual] = complete_output(hidden, stream.residual, batch, {}, path,
      !already_reduced && path.output.group && !path.output_move_completes_sum, update);
  return record_output(value, residual, stream, update);
}
bool ExitPolicy::batch_allows_deferred_sum(ForwardBatch& batch, const ExitFacts& facts) const {
  if (!accepts(plan.runtime.ffn_has_tokens, batch)) return false;
  if (facts.single_sum) return true;
  if (!facts.fused_consumer_sum) return false;
  if (plan.fusions && accepts(plan.fusions->can_defer_all_reduce, batch)) return true;
  if (accepts(plan.runtime.flashinfer_ar_fusion_applies, batch)) return true;
  return residual_batch::stream_of(batch).residual.defined() &&
      accepts(plan.runtime.aiter_ar_fusion_applies, batch);
}
ExitDecision ExitPolicy::decide(ForwardBatch& batch, const StagePath& path, Update update) const {
  std::optional<ExitDpStep> dp_step;
  if (path.returns_over_dp && (!plan.runtime.prefer_dp_reduce_scatter ||
                               plan.runtime.prefer_dp_reduce_scatter(batch))) {
    if (path.exit.reduce_scatterv && accepts(plan.runtime.can_use_dp_reduce_scatterv, batch))
      dp_step = ExitDpStep::REDUCE_SCATTERV;
    else if (path.output.may_reduce_scatter && batch.dp_padding_mode == DpPaddingMode::MAX_LEN &&
             accepts(plan.runtime.can_use_dp_reduce_scatter, batch))
      dp_step = ExitDpStep::REDUCE_SCATTER;
  }
  const bool in_scatter = dp_step.has_value() || path.exit.sum_in_reduce_scatter;
  // Copy the policy (a borrowed immutable plan), not a pointer to the temporary
  // FfnExit constructor's policy. Forward owns every deferred callback below.
  auto complete = [policy = *this, &batch, &path, dp_step, update, in_scatter](auto h, auto r)
      -> std::pair<ProducerOutput, at::Tensor> {
    auto [value, residual] = policy.complete_output(h, r, batch, dp_step, path,
        path.output.group.has_value() && !in_scatter, update);
    return {value, residual};
  };
  std::optional<bool> custom_defer;
  const auto& custom = path.output.sum_impl;
  if (custom && custom->can_defer) custom_defer = custom->can_defer(batch);
  if (custom_defer == false) return {false, in_scatter, complete};
  const bool finalize = plan.fusions && accepts(plan.fusions->can_defer_finalize, batch);
  if (path.writes_at_handoff || (!path.output.may_defer_to_next && !(plan.terminal && finalize)))
    return {false, in_scatter, complete};
  const bool defers = finalize || (path.exit.may_defer_sum &&
      (custom_defer ? *custom_defer : batch_allows_deferred_sum(batch, path.exit)) && !in_scatter && !dp_step);
  if (defers) {
    const auto group = plan.runtime.resolve(*path.output.group);
    TensorTransform reduce, sum;
    if (path.returns_over_dp)
      reduce = [run = plan.runtime.all_reduce_to_dp_local, group, &batch](auto h) {
        return run(group, h, batch);
      };
    else if (custom)
      sum = [run = custom->run, &batch](auto h) { return run(h, batch); };
    return {finalize, in_scatter, [group, reduce, sum](auto h, auto r) {
      return std::pair<ProducerOutput, at::Tensor>{
          UnreducedOutput(h, reduce ? nullptr : group, reduce, sum), r};
    }};
  }
  if (dp_step && !plan.terminal && path.returns_over_dp && !path.output.update->applied_at_exit) {
    auto reduce = [run = plan.runtime.to_dp_local, step = *dp_step, &batch](auto h) {
      return run(step, h, batch);
    };
    return {finalize, in_scatter, [reduce](auto h, auto r) {
      return std::pair<ProducerOutput, at::Tensor>{UnreducedOutput(h, {}, reduce), r};
    }};
  }
  return {finalize, in_scatter, complete};
}
MixerExit::MixerExit(const ExitPolicy& policy, ForwardBatch& batch, const std::any& context)
    : boundary_(policy), batch_(batch), stream_(batch.residual_stream) {
  const auto& path = policy.plan.path_for(batch);
  update_ = bind_update(path.output.update, batch, context);
  group_ = path.output.group;
  declared_ = path.output.always_partial ? group_ : std::nullopt;
  defers_ = path.exit.defers_mixer_sum;
}
LayerOutput MixerExit::finish(at::Tensor hidden) {
  ProducerOutput output = hidden;
  if (defers_) output = UnreducedOutput(hidden, boundary_.plan.runtime.resolve(SumGroup::TP));
  else if (!declared_ && group_)
    output = boundary_.plan.runtime.sum_output(hidden, *group_, batch_, update_->quantized_sum);
  return stream_->record(output, update_, declared_ ? std::optional{boundary_.declared_sum(*declared_)} : std::nullopt);
}
FfnExit::FfnExit(const ExitPolicy& policy, ForwardBatch& batch, const std::any& context)
    : batch_(batch), stream_(batch.residual_stream) {
  const auto& path = policy.plan.path_for(batch);
  update_ = bind_update(path.output.update, batch, context);
  decision_ = policy.decide(batch, path, update_);
  defer_moe_finalize = decision_.defer_moe_finalize;
  if (path.exit.sum_left_to_next_input)
    declared_ = policy.declared_sum(*path.exit.sum_left_to_next_input);
}
void FfnExit::run(const std::function<void(FfnExit&)>& body) {
  ForwardFlagScope scope(&ForwardContext::defer_moe_finalize, defer_moe_finalize);
  body(*this);
}
LayerOutput FfnExit::finish(ProducerOutput hidden) {
  auto residual = stream_->residual;
  if (auto* value = std::get_if<at::Tensor>(&hidden))
    std::tie(hidden, residual) = decision_.complete(*value, residual);
  else if (!defer_moe_finalize) throw std::logic_error("unrequested deferred MoE handoff");
  return ExitPolicy::record_output(hidden, residual, *stream_, update_, declared_);
}
}  // namespace qvac_grid::layer_boundary
