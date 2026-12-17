#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/unquantized.h"
#include <stdexcept>
#include <utility>

namespace qvac_grid {
FusedMoE::FusedMoE(MoeRunnerConfig config,
                   std::unique_ptr<FusedMoEMethodBase> method,
                   at::Tensor local_expert_mapping)
    : config_(std::move(config)), quant_method_(std::move(method)) {
  initialize(std::move(local_expert_mapping));
}
FusedMoE::FusedMoE(MoeRunnerConfig config, const QuantizationConfig* quant,
    std::string_view prefix, MoeMethodConfig binding, at::Tensor mapping)
    : method_config_(&binding), config_(std::move(config)) {
  if (binding.runner_backend.empty()) binding.runner_backend = moe_runner_backend();
  if (!binding.capability) binding.capability = device_capability(binding.device);
  if (quant) quant_method_ = quant->get_quant_method(*this, prefix);
  if (!quant_method_) {
    if (!binding.kernels)
      throw std::invalid_argument("UnquantizedFusedMoEMethod requires a kernel package");
    // UnquantizedFusedMoEMethod(use_flashinfer_trtllm_moe=...) from the
    // layer's runner; only the Triton runner reads package tuning maps.
    const bool trtllm = UnquantizedFusedMoEMethod::uses_flashinfer_trtllm(binding.runner_backend);
    json::Value tables;
    if (!trtllm) {
      const auto& tuning = binding.kernels->data("tuning").object();
      const auto found = tuning.find("unquantized_moe");
      if (found == tuning.end())
        throw std::invalid_argument("MoE runner backend '" + binding.runner_backend + "' for " + std::string(prefix) +
            " needs unquantized Triton MoE configurations, which kernel package " +
            binding.kernels->manifest().manifest_id() + " does not contain");
      tables = found->second;
    }
    quant_method_ = std::make_unique<UnquantizedFusedMoEMethod>(
        *binding.kernels, binding.device, tables, binding.runner_backend);
  }
  initialize(std::move(mapping));
  method_config_ = nullptr;
}
const MoeMethodConfig& FusedMoE::method_config() const {
  if (!method_config_) throw std::logic_error("MoE method binding is construction-only");
  return *method_config_;
}
void FusedMoE::initialize(at::Tensor local_expert_mapping) {
  if (!quant_method_ || config_.num_experts <= 0 || config_.hidden_size <= 0 ||
      config_.intermediate_size_per_partition <= 0 || config_.top_k <= 0 ||
      config_.top_k > config_.num_experts)
    throw std::invalid_argument(
        "FusedMoE: invalid dimensions or missing quant_method");
  if (config_.num_local_experts != config_.num_experts && !local_expert_mapping.defined())
    throw std::invalid_argument(
        "FusedMoE: expert-parallel dispatcher not installed");
  if (config_.num_local_experts <= 0 || config_.num_local_experts > config_.num_experts ||
      (local_expert_mapping.defined() &&
       (local_expert_mapping.dim() != 1 ||
        local_expert_mapping.numel() != config_.num_experts ||
        local_expert_mapping.scalar_type() != at::kInt)))
    throw std::invalid_argument("FusedMoE: invalid local expert mapping");
  if (config_.no_combine)
    throw std::invalid_argument(
        "FusedMoE: no_combine dispatcher not installed");
  dispatcher_.set_local_expert_mapping(std::move(local_expert_mapping));
  quant_method_->create_weights(*this);
  quant_method_->create_moe_runner(*this, config_);
}
void FusedMoE::process_weights_after_loading() {
  if (ready_)
    throw std::logic_error("FusedMoE: weights already processed");
  quant_method_->process_weights_after_loading(*this);
  ready_ = true;
}
void FusedMoE::check_bypassed(const at::Tensor &hidden, const BypassedTopKOutput &routing) const {
  const auto& logits = routing.router_logits;
  if (quant_method_->topk_output_format() != TopKOutputFormat::Bypassed)
    throw std::invalid_argument("FusedMoE: quantization method does not implement bypassed routing");
  if (hidden.dim() != 2 || hidden.size(1) != config_.hidden_size ||
      !routing.hidden_states.is_same(hidden) || logits.dim() != 2 ||
      logits.device() != hidden.device() || logits.size(0) != hidden.size(0) ||
      logits.size(1) + config_.num_fused_shared_experts != config_.num_experts ||
      routing.topk_config.top_k != config_.top_k ||
      routing.topk_config.num_shared_topk_slots() != config_.num_fused_shared_experts)
    throw std::invalid_argument("FusedMoE: incompatible bypassed dispatch input");
}
void FusedMoE::check_standard(const at::Tensor &hidden, const StandardTopKOutput &topk) const {
  if (hidden.dim() != 2 || hidden.size(1) != config_.hidden_size ||
      topk.topk_ids.dim() != 2 ||
      topk.topk_weights.sizes() != topk.topk_ids.sizes() ||
      topk.topk_ids.size(0) != hidden.size(0) ||
      topk.topk_ids.size(1) != config_.top_k ||
      topk.topk_ids.device() != hidden.device() ||
      topk.topk_weights.device() != hidden.device() ||
      topk.topk_ids.scalar_type() != at::kInt)
    throw std::invalid_argument(
        "FusedMoE: incompatible standard dispatch input");
}
DeferredFinalizeOutput FusedMoE::forward_deferred_finalize(const at::Tensor &hidden,
                                                           const TopKOutput &output) {
  // flashinfer_trtllm_deferred_finalize_context wraps run_moe_core. Routing
  // must use the method's top-k format.
  if (!ready_)
    throw std::logic_error("FusedMoE: weights not processed after loading");
  const auto* bypassed = std::get_if<BypassedTopKOutput>(&output);
  if (!supports_deferred_finalize() || hidden.size(0) == 0 ||
      (bypassed != nullptr) != (topk_output_format() == TopKOutputFormat::Bypassed))
    throw std::invalid_argument("FusedMoE: unsupported deferred finalize input or method");
  if (bypassed) check_bypassed(hidden, *bypassed);
  else check_standard(hidden, std::get<StandardTopKOutput>(output));
  // The method's own gather takes int32 IDs (checked above) and scales
  // float32 route weights.
  const auto* standard = std::get_if<StandardTopKOutput>(&output);
  auto dispatched = dispatcher_.dispatch(hidden, output, standard &&
      standard->topk_weights.scalar_type() == at::kFloat &&
      quant_method_->maps_local_experts(standard->topk_ids.numel()));
  dispatched.defer_finalize = true;
  auto combined = quant_method_->apply(*this, dispatched);
  if (!combined.deferred)
    throw std::logic_error("FusedMoE: method returned no deferred finalize output");
  return std::move(*combined.deferred);
}
at::Tensor FusedMoE::forward(const at::Tensor &hidden,
                             const TopKOutput &output) {
  if (!ready_)
    throw std::logic_error("FusedMoE: weights not processed after loading");
  if (const auto* bypassed = std::get_if<BypassedTopKOutput>(&output)) {
    check_bypassed(hidden, *bypassed);
    if (hidden.size(0) == 0) return at::empty_like(hidden);
    return dispatcher_.combine(quant_method_->apply(*this, dispatcher_.dispatch(hidden, output)));
  }
  const auto& topk = std::get<StandardTopKOutput>(output);
  check_standard(hidden, topk);
  if (hidden.size(0) == 0) return at::empty_like(hidden);
  auto dispatched = dispatcher_.dispatch(hidden, topk, quant_method_->takes_global_experts());
  auto combined = quant_method_->apply(*this, dispatched);
  return dispatcher_.combine(combined);
}
} // namespace qvac_grid
