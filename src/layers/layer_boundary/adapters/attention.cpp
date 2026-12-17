#include "qvac_grid/layers/layer_boundary/adapters/attention.h"
#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/distributed/nccl_group.h"

namespace qvac_grid::layer_boundary {
AttentionInputs::AttentionInputs(ComputeInput hidden, ForwardBatch& batch,
    QkvLatent hook, TpGather gather, bool pre_gathered)
    : hidden_states_local_(std::move(hidden)), batch_(batch),
      qkv_latent_func_(std::move(hook)), gather_(std::move(gather)),
      is_pre_gathered_(pre_gathered) {}
at::Tensor AttentionInputs::fetch_qkv_latent() {
  if (qkv_latent_.defined()) return qkv_latent_;
  if (!qkv_latent_func_) throw std::logic_error("attention QKV hook is not bound");
  qkv_latent_ = qkv_latent_func_(hidden_states_local_, batch_);
  if (AttnTpContext::input_scattered() && !is_pre_gathered_) {
    if (!gather_) throw std::logic_error("attention input gather is not bound");
    qkv_latent_ = gather_(qkv_latent_, batch_);
  }
  return qkv_latent_;
}
AttnTpContext::AttnTpContext(const FactoryConfig& c, AttentionContextConfig a)
    : allow_input_scattered_(input_scattered_configured(c) && a.accelerator &&
          a.q_lora_rank.has_value() && (a.is_mhc || !a.is_dsa) &&
          !a.piecewise_prefill && !a.eagle3), is_dsa_(a.is_dsa) {}
bool AttnTpContext::use_input_scattered(const ForwardBatch& b) const {
  return allow_input_scattered_ && is_extend(b.forward_mode) &&
      !is_target_verify(b.forward_mode) && b.input_ids.defined() && !b.can_run_tbo();
}
bool AttnTpContext::input_scattered() { return get_forward_context().attn_input_scattered; }
void AttnTpContext::set_attn_inputs(std::shared_ptr<AttentionInputs> inputs) {
  get_forward_context().attn_inputs = std::move(inputs);
}
at::Tensor AttnTpContext::fetch_qkv_latent() {
  const auto inputs = get_forward_context().attn_inputs;
  if (!inputs) throw std::logic_error("no attention inputs in the active forward");
  return inputs->fetch_qkv_latent();
}
void AttnTpContext::clear_attn_inputs() { get_forward_context().attn_inputs.reset(); }
AttentionInputScope::AttentionInputScope(const AttnTpContext& context, const ForwardBatch& batch)
    : context_(get_forward_context()),
      flag_(&ForwardContext::attn_input_scattered, context.use_input_scattered(batch)) {}
AttentionInputScope::~AttentionInputScope() { context_.attn_inputs.reset(); }
ComputeInput attn_input_default(ComputeInput h, ForwardBatch& b, QkvLatent hook, TpGather gather) {
  if (hook) AttnTpContext::set_attn_inputs(std::make_shared<AttentionInputs>(h, b,
      std::move(hook), std::move(gather)));
  return h;
}
ComputeInput attn_input_scattered(ComputeInput h, ForwardBatch& b, QkvLatent hook,
    TpGather gather, const AttnTpContext& context) {
  if (context.is_dsa() || !hook) {
    if (!gather) throw std::logic_error("attention input gather is not bound");
    h = gather(std::get<at::Tensor>(h), b);
  }
  if (hook) AttnTpContext::set_attn_inputs(std::make_shared<AttentionInputs>(h, b,
      std::move(hook), std::move(gather), context.is_dsa()));
  return h;
}
at::Tensor tp_gather(at::Tensor h, ForwardBatch& b, NcclGroup& group) {
  auto output = at::empty({b.input_ids.size(0), h.size(-1)}, h.options());
  group.all_gather_into_tensor(output, h);
  return output;
}
}  // namespace qvac_grid::layer_boundary
