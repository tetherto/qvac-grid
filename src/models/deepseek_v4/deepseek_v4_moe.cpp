#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"

#include "qvac_grid/layers/moe/mxfp4_flashinfer.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/moe/humming_tp_channels.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
DeepseekV2MoE::DeepseekV2MoE(DeepseekV4Weights &weights,
                             const DeepseekV4ModelConfig &config,
                             DeepseekAotOps &ops, DeepGemmAot &deep_gemm,
                             std::int64_t layer_id,
                             std::int64_t tensor_parallel_size)
    : DeepseekV2MoE(weights, config, ops, deep_gemm,
                    "model.layers." + std::to_string(layer_id) + ".mlp",
                    layer_id < config.num_hash_layers, tensor_parallel_size) {
  if (layer_id < 0 || layer_id >= config.num_hidden_layers)
    throw std::invalid_argument("invalid DeepSeek MoE layer id");
}

DeepseekV2MoE::DeepseekV2MoE(DeepseekV4Weights &weights,
                             const DeepseekV4ModelConfig &config,
                             DeepseekAotOps &ops, DeepGemmAot &deep_gemm,
                             std::string prefix, bool hash_routing,
                             std::int64_t tensor_parallel_size)
    : config_(&config), ops_(&ops), num_sms_(deep_gemm.num_sms()),
      marlin_kernels_(make_marlin_moe_kernels(ops.kernels())) {
  // moe_intermediate_size is sharded across the TP group; the packaged
  // Marlin experts are the per-rank partition.
  config.validate_tensor_parallel(tensor_parallel_size);
  const std::int64_t local_intermediate =
      config.moe_intermediate_size / tensor_parallel_size;
  if (weights.tensor_parallel_size() != tensor_parallel_size)
    throw std::invalid_argument(
        "DeepSeek MoE TP size differs from the loaded weights' partition");
  // The shared experts' MLP (intermediate size moe_intermediate_size *
  // n_shared_experts) on the shared parallel linears.
  const std::int64_t shared_intermediate =
      config.moe_intermediate_size * config.n_shared_experts;
  const std::string shared = prefix + ".shared_experts";
  shared_gate_up_ = std::make_unique<MergedColumnParallelLinear>(
      config.hidden_size,
      std::vector<std::int64_t>{shared_intermediate, shared_intermediate},
      deepseek_v4_linear_options(weights, deep_gemm.kernels(),
                                 shared + ".gate_up_proj"));
  deepseek_v4_load_linear(*shared_gate_up_, weights,
                          {shared + ".gate_up_proj"});
  shared_down_ = std::make_unique<RowParallelLinear>(
      shared_intermediate, config.hidden_size,
      deepseek_v4_linear_options(weights, deep_gemm.kernels(),
                                 shared + ".down_proj"),
      /*input_is_parallel=*/true, /*reduce_results=*/false);
  deepseek_v4_load_linear(*shared_down_, weights, {shared + ".down_proj"});
  gate_weight_ = &weights.tensor(prefix + ".gate.weight");
  TopKConfig topk;
  topk.top_k = config.num_experts_per_tok;
  topk.scoring_func = config.scoring_func;
  topk.renormalize = config.norm_topk_prob;
  topk.routed_scaling_factor = config.routed_scaling_factor;
  topk.apply_routed_scaling_factor_on_output = true; // Marlin folds it in TopK.
  TopKDeviceOps routing_ops;
  routing_ops.sqrtsoftplus = [&ops](const at::Tensor& logits, const at::Tensor& bias,
      int64_t k, double scale, bool log1p) {
    return ops.sqrtsoftplus_topk(logits, bias, k, scale, log1p);
  };
  routing_ops.hash = [&ops](const at::Tensor& logits, const at::Tensor& ids,
      const at::Tensor& table, double scale) { return ops.hash_topk(logits, ids, table, scale); };
  if (hash_routing) {
    hash_topk_ = std::make_unique<HashTopK>(topk, config.n_routed_experts,
        config.vocab_size, routing_ops, weights.tensor(prefix + ".topk.tid2eid"));
  } else {
    topk.correction_bias = weights.tensor(prefix + ".gate.e_score_correction_bias");
    topk_ = std::make_unique<TopK>(topk, routing_ops);
  }
  if (gate_weight_->scalar_type() != at::kBFloat16 ||
      gate_weight_->sizes() !=
          at::IntArrayRef({config.n_routed_experts, config.hidden_size}) ||
      shared_gate_up_->output_size_per_partition != 2 * local_intermediate ||
      shared_down_->input_size_per_partition != local_intermediate) {
    throw std::runtime_error("invalid DeepSeek MoE checkpoint ABI");
  }

  // The checkpoint parameters are replaced with their Marlin-packed tensors.
  // Consume the four source tensors here so the model does not retain a
  // second complete copy of every routed expert after packing.
  at::Tensor raw_w13 =
      weights.take_tensor(prefix + ".experts.gate_up_proj.weight");
  at::Tensor raw_w2 = weights.take_tensor(prefix + ".experts.down_proj.weight");
  at::Tensor raw_s13 =
      weights.take_tensor(prefix + ".experts.gate_up_proj.weight_scale_inv");
  at::Tensor raw_s2 =
      weights.take_tensor(prefix + ".experts.down_proj.weight_scale_inv");
  MoeRunnerConfig runner;
  runner.num_experts = runner.num_local_experts = config.n_routed_experts;
  runner.hidden_size = config.hidden_size;
  runner.intermediate_size_per_partition = local_intermediate;
  runner.top_k = config.num_experts_per_tok;
  runner.swiglu_limit = config.swiglu_limit;
  runner.inplace = false;
  Mxfp4MoeWeights expert_weights{std::move(raw_w13), std::move(raw_w2),
                                std::move(raw_s13), std::move(raw_s2)};
  MoeMethodConfig binding;
  binding.runner_backend = config.moe_runner_backend;
  binding.mxfp4 = std::move(expert_weights); binding.marlin = marlin_kernels_;
  binding.kernels = &deep_gemm.kernels(); binding.device = weights.device();
  binding.num_sms = num_sms_; binding.tp_size = tensor_parallel_size;
  binding.tp_rank = weights.tensor_parallel_rank();
  experts_ = std::make_unique<FusedMoE>(runner, weights.quant_config(), prefix + ".experts", std::move(binding));
  experts_->process_weights_after_loading();
}

DeepseekV2MoE::DeepseekV2MoE(
    const DeepseekV4ModelConfig& config, DeepseekAotOps& ops,
    std::int64_t num_sms, LinearBase& shared_gate_up, LinearBase& shared_down,
    const at::Tensor& gate, const at::Tensor& correction_bias,
    at::Tensor w13, at::Tensor w2, at::Tensor s13, at::Tensor s2,
    std::int64_t tp, bool log1p, const PackageKernels* kernels, std::int64_t ep, std::int64_t ep_rank)
    : DeepseekV2MoE(config, ops, num_sms, shared_gate_up, shared_down, gate, correction_bias,
          Mxfp4MoeWeights{std::move(w13), std::move(w2), std::move(s13), std::move(s2)},
          tp, log1p, kernels, ep, ep_rank) {}

DeepseekV2MoE::DeepseekV2MoE(
    const DeepseekV4ModelConfig& config, DeepseekAotOps& ops,
    std::int64_t num_sms, LinearBase& shared_gate_up, LinearBase& shared_down,
    const at::Tensor& gate, const at::Tensor& correction_bias,
    std::variant<Mxfp4MoeWeights, Nvfp4MoeWeights> weights,
    std::int64_t tp, bool log1p, const PackageKernels* kernels, std::int64_t ep, std::int64_t ep_rank)
    : config_(&config), ops_(&ops), num_sms_(num_sms),
      shared_gate_up_view_(&shared_gate_up), shared_down_view_(&shared_down),
      gate_weight_(&gate),sqrtsoftplus_log1p_(log1p) {
  if (tp<=0 || config.moe_intermediate_size<=0 || config.moe_intermediate_size%tp ||
      num_sms<=0 || config.n_routed_experts<=0 || config.num_experts_per_tok<=0 ||
      config.num_experts_per_tok>config.n_routed_experts ||
      config.scoring_func!="sqrtsoftplus" || !config.norm_topk_prob ||
      config.n_group!=1 || config.topk_group!=1 || config.num_hash_layers!=0)
    throw std::invalid_argument("unsupported loaded DeepSeek MoE configuration");
  // --moe-runner-backend (the model config's, else the server flag): Marlin
  // (Mxfp4MarlinMoEMethod folds the routed scaling factor into the router,
  // fuse_routed_scaling_factor_in_topk), humming (Mxfp4HummingMoEMethod: the
  // router leaves the weights unscaled and moe_fused_mul_sum applies the
  // factor) or flashinfer_mxfp4 (TRT-LLM experts on SM100/SM103). Unset or
  // auto selects flashinfer_mxfp4 on SM100/SM103 and Marlin elsewhere.
  const int capability = device_capability(gate.device());
  const auto requested = config.moe_runner_backend.empty() ? moe_runner_backend()
                                                           : config.moe_runner_backend;
  const bool nvfp4 = std::holds_alternative<Nvfp4MoeWeights>(weights);
  if (nvfp4) {
    runner_backend_ = (requested.empty() || requested == "auto") && (capability == 100 || capability == 103)
        ? "flashinfer_trtllm" : resolve_moe_runner_backend("modelopt_fp4", false, requested, capability);
    if (runner_backend_ != "marlin" && runner_backend_ != "humming" && runner_backend_ != "humming_adaptive" &&
        !(runner_backend_ == "flashinfer_trtllm" && (capability == 100 || capability == 103)))
      throw std::invalid_argument("NVFP4 routed experts in this model require a Marlin or Humming W4A16 runner, "
                                  "or TRT-LLM on SM100/SM103");
  } else runner_backend_ = requested.empty() || requested == "auto"
      ? (capability == 100 || capability == 103 ? "flashinfer_mxfp4" : "marlin")
      : resolve_moe_runner_backend("fp8", true, requested, capability);
  const bool adaptive = runner_backend_ == "humming_adaptive";
  const bool bf16_tp = runner_backend_ == "humming_tp_bf16";
  if (bf16_tp && ep != 1)
    throw std::invalid_argument("BF16 TP Humming requires tensor-sharded experts");
  const bool humming = adaptive || bf16_tp || runner_backend_ == "humming";
  const bool nvfp4_trtllm = nvfp4 && runner_backend_ == "flashinfer_trtllm";
  const bool trtllm = nvfp4_trtllm ||
      (runner_backend_ == "flashinfer_mxfp4" && (capability == 100 || capability == 103));
  if (!humming && runner_backend_ != "marlin" && !trtllm)
    throw std::invalid_argument("loaded DeepSeek MoE supports --moe-runner-backend marlin, humming or "
                                "(on SM100/SM103) flashinfer_mxfp4, not " + runner_backend_);
  if (humming && !kernels)
    throw std::invalid_argument("humming DeepSeek MoE needs the package's runtime-compile kernels");
  // The EP size must divide TP and n_routed_experts.
  if (ep<=0 || tp%ep || ep_rank<0 || ep_rank>=ep || config.n_routed_experts%ep)
    throw std::invalid_argument("DeepSeek MoE expert parallelism requires --ep-size dividing "
        "the TP size and n_routed_experts");
  const auto experts=config.n_routed_experts, hidden=config.hidden_size;
  const auto local_experts=experts/ep;
  const auto shard_width = config.moe_intermediate_size / (tp / ep);
  const auto& w13 = std::visit([](const auto& w) -> const at::Tensor& { return w.w13; }, weights);
  const auto local = adaptive && ep == 1 ? w13.size(1) / 2 : shard_width;
  const auto shared_local=config.moe_intermediate_size/tp;
  // The selected MXFP4 method validates and repacks this logical layout.
  if (gate.sizes()!=at::IntArrayRef({experts,hidden}) || gate.scalar_type()!=at::kBFloat16 ||
      correction_bias.sizes()!=at::IntArrayRef({experts}) || correction_bias.scalar_type()!=at::kFloat ||
      w13.dim()!=3 || w13.size(0)!=local_experts || w13.size(1)!=2*local ||
      (shared_gate_up.output_size_per_partition!=2*shared_local*config.n_shared_experts &&
       shared_gate_up.output_size_per_partition!=2*config.moe_intermediate_size*config.n_shared_experts) ||
      shared_down.input_size_per_partition*2!=shared_gate_up.output_size_per_partition)
    throw std::invalid_argument("invalid loaded DeepSeek MoE parameter shapes");
  for (const auto& t:{gate,correction_bias,w13})
    if (!t.is_cuda() || t.device()!=gate.device() || !t.is_contiguous())
      throw std::invalid_argument("loaded MoE parameters require contiguous CUDA storage");

  TopKConfig topk;
  topk.top_k=config.num_experts_per_tok;
  topk.scoring_func=config.scoring_func;
  topk.renormalize=config.norm_topk_prob;
  topk.routed_scaling_factor=config.routed_scaling_factor;
  topk.apply_routed_scaling_factor_on_output=!humming && (!nvfp4 || nvfp4_trtllm);
  topk.correction_bias=correction_bias;
  topk.sqrtsoftplus_log1p = log1p;
  TopKDeviceOps routing_ops;
  routing_ops.sqrtsoftplus = [&ops, apply=topk.apply_routed_scaling_factor_on_output](const at::Tensor& logits, const at::Tensor& bias,
      int64_t k, double scale, bool logarithmic) {
    return ops.sqrtsoftplus_topk(logits, bias, k, scale, logarithmic, {}, {}, std::nullopt, 0.0, apply);
  };
  topk_ = std::make_unique<TopK>(topk, routing_ops);
  MoeRunnerConfig runner;
  runner.num_experts=config.n_routed_experts;
  runner.num_local_experts=local_experts;
  runner.local_expert_offset=ep_rank*local_experts;
  runner.hidden_size=config.hidden_size;
  runner.intermediate_size_per_partition=local;
  runner.top_k=config.num_experts_per_tok;
  runner.swiglu_limit=config.swiglu_limit;
  runner.inplace=false;
  if (humming || (nvfp4 && !nvfp4_trtllm)) runner.routed_scaling_factor=config.routed_scaling_factor;
  // StandardDispatcher.local_expert_mapping: this rank's contiguous block of
  // routed experts, every other expert -1.
  at::Tensor mapping;
  if (ep>1) {
    mapping=at::full({experts},-1,gate.options().dtype(at::kInt));
    mapping.narrow(0,ep_rank*local_experts,local_experts)
        .copy_(at::arange(local_experts,gate.options().dtype(at::kInt)));
  }
  // Marlin modules exist only in packages that serve the Marlin runner.
  if (runner_backend_ == "marlin") marlin_kernels_ = make_marlin_moe_kernels(ops.kernels());
  Fp8Config quant(true, "dynamic", {}, std::nullopt, {});
  quant.is_fp4_experts = true;
  MoeMethodConfig binding;
  binding.runner_backend = humming ? "humming" : runner_backend_;
  if (humming && !bf16_tp && !nvfp4) binding.activation_dtype = at::kFloat8_e4m3fn;
  binding.device = w13.device();
  binding.kernels = kernels ? kernels : &ops.kernels();
  ModelOptFp4Config nv_quant(true, std::nullopt, 16, {}, {});
  if (nvfp4) {
    binding.nvfp4 = std::move(std::get<Nvfp4MoeWeights>(weights));
    if (nvfp4_trtllm) {
      // TRT-LLM takes w13 as [up; gate] (the loader stores [gate; up]) and a
      // local intermediate size divisible by 64: pad each half with zero rows.
      auto& w = binding.nvfp4;
      const auto padded = (local + 63) / 64 * 64;
      const auto rows = [&](const at::Tensor& t, std::uint8_t fill) {
        const auto src = t.view(at::kByte);
        auto out = at::full({t.size(0), 2 * padded, t.size(2)}, fill, src.options());
        out.narrow(1, 0, local).copy_(src.narrow(1, local, local));
        out.narrow(1, padded, local).copy_(src.narrow(1, 0, local));
        return out;
      };
      const auto columns = [&](const at::Tensor& t, std::int64_t n, std::uint8_t fill) {
        const auto src = t.view(at::kByte);
        auto out = at::full({t.size(0), t.size(1), n}, fill, src.options());
        out.narrow(2, 0, t.size(2)).copy_(src);
        return out;
      };
      constexpr std::uint8_t kE4m3One = 0x38;
      w.w13 = rows(w.w13, 0);
      w.s13 = rows(w.s13, kE4m3One).view(at::kFloat8_e4m3fn);
      w.w2 = columns(w.w2, padded / 2, 0);
      w.s2 = columns(w.s2, padded / 16, kE4m3One).view(at::kFloat8_e4m3fn);
      runner.intermediate_size_per_partition = padded;
      binding.precomputed_routing = true;
    }
    binding.supports_bf16_atomic_add = capability >= 90;
  } else {
    binding.mxfp4 = std::move(std::get<Mxfp4MoeWeights>(weights));
    const auto& w = binding.mxfp4;
    for (const auto& t : {w.w13, w.w2, w.s13, w.s2})
      if (t.device() != gate.device() || !t.is_contiguous())
        throw std::invalid_argument("invalid MXFP4 expert device or stride");
    if (w.w13.element_size()!=1 || w.w2.element_size()!=1 ||
        w.s13.scalar_type()!=at::kFloat8_e8m0fnu || w.s2.scalar_type()!=at::kFloat8_e8m0fnu)
      throw std::invalid_argument("invalid MXFP4 expert parameter dtypes");
  }
  binding.marlin = marlin_kernels_; binding.num_sms = num_sms;
  const QuantizationConfig* expert_quant = nvfp4 ? static_cast<QuantizationConfig*>(&nv_quant) : &quant;
  experts_ = std::make_unique<FusedMoE>(runner, expert_quant, "experts", std::move(binding),
                                        std::move(mapping));
  experts_->process_weights_after_loading();
}

DeepseekV4RoutingOutput
DeepseekV2MoE::route(const at::Tensor &hidden_states,
                     const at::Tensor &input_ids,const at::Tensor& correction_bias_alt,
                     std::optional<std::int64_t> bias_alt_token_id,double renormalize_epsilon) const {
  DeepseekV4RoutingOutput result;
  result.logits = hidden_states.size(0) <= 16
                      ? ops_->tiny_router_gemm(hidden_states, *gate_weight_)
                      : ops_->linear_bf16_fp32(hidden_states, *gate_weight_);
  if(correction_bias_alt.defined()) {
    if(!topk_ || hash_topk_ || !bias_alt_token_id)
      throw std::invalid_argument("token-specific correction requires the ordinary sqrtsoftplus router");
    const auto& c=topk_->config();
    std::tie(result.weights,result.ids)=ops_->sqrtsoftplus_topk(result.logits,c.correction_bias,c.top_k,
        c.routed_scaling_factor.value(),sqrtsoftplus_log1p_,correction_bias_alt,input_ids,bias_alt_token_id,
        renormalize_epsilon,c.apply_routed_scaling_factor_on_output);
    return result;
  }
  auto routed =
      hash_topk_ ? hash_topk_->forward(hidden_states, result.logits, input_ids)
                 : topk_->forward(hidden_states, result.logits);
  result.weights = std::move(routed.topk_weights);
  result.ids = std::move(routed.topk_ids);
  return result;
}

void DeepseekV2MoE::exclude_rows(DeepseekV4RoutingOutput &routing,
                                 const at::Tensor &rows) const {
  if (!rows.defined()) return;
  if (!shared_gate_up_view_ && config_->moe_runner_backend != "marlin") return;
  if (rows.dim() != 2 || rows.size(1) != 1 || rows.scalar_type() != at::kBool ||
      !routing.ids.defined() || routing.ids.dim() != 2 ||
      rows.size(0) != routing.ids.size(0) || rows.device() != routing.ids.device())
    throw std::invalid_argument("MoE excluded rows must be a bool [tokens, 1] mask on the routing device");
  routing.ids.masked_fill_(rows, -1);
}

at::Tensor DeepseekV2MoE::shared_expert(const at::Tensor &hidden_states) const {
  const auto *up = shared_gate_up_view_ ? shared_gate_up_view_ : shared_gate_up_.get();
  const auto *down = shared_down_view_ ? shared_down_view_ : shared_down_.get();
  at::Tensor gate_up = up->forward(hidden_states);
  at::Tensor activated =
      ops_->silu_and_mul_clamp(gate_up, config_->swiglu_limit);
  return down->forward(activated.contiguous());
}

at::Tensor
DeepseekV2MoE::routed_experts(const at::Tensor &hidden_states,
                              const DeepseekV4RoutingOutput &routing) const {
  return experts_->forward(hidden_states,
                           {routing.weights, routing.ids, routing.logits});
}

DeferredFinalizeOutput DeepseekV2MoE::routed_experts_deferred(const at::Tensor& hidden,
    const DeepseekV4RoutingOutput& routing) const {
  return experts_->forward_deferred_finalize(hidden, StandardTopKOutput{routing.weights, routing.ids, routing.logits});
}

at::Tensor DeepseekV2MoE::finish_expert_rows(const DeferredFinalizeOutput& parts,
    std::int64_t start, const at::Tensor& shared, const at::Tensor& destination) const {
  DeferredFinalizeOutput child{parts.gemm2_out, parts.expert_weights.narrow(0, start, shared.size(0)),
      parts.expanded_idx_to_permuted_idx.narrow(0, start, shared.size(0)), parts.top_k};
  return destination.defined() ? experts_->finalize_deferred_into(child, shared, destination)
                               : experts_->finalize_deferred(child, shared);
}

MarlinMoeTrace DeepseekV2MoE::routed_experts_trace(
    const at::Tensor &hidden_states,
    const DeepseekV4RoutingOutput &routing,
    const MarlinMoeTrace *replay_alignment) const {
  const auto& runner = shared_gate_up_view_ ? runner_backend_ : config_->moe_runner_backend;
  if (runner != "marlin")
    throw std::invalid_argument("Marlin trace requires --moe-runner-backend marlin");
  if (experts_->local_expert_mapping().defined())
    throw std::invalid_argument("Marlin trace takes global ids; it does not dispatch expert parallelism");
  return fused_marlin_moe(hidden_states,
                          {routing.weights, routing.ids, routing.logits},
                          build_marlin_moe_quant_info(*experts_),
                          experts_->config(), marlin_kernels_, num_sms_, replay_alignment);
}

} // namespace qvac_grid
