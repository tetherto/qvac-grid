#include "qvac_grid/models/glm5_next/glm5_next_moe.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/layers/moe/fp8_flashinfer_trtllm.h"
#include "qvac_grid/layers/moe/topk_triton.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <ATen/cuda/CUDAEvent.h>
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include <stdexcept>
#include <tuple>
namespace qvac_grid {
namespace {
void add_expert_mapping(ModelWeights& weights, const std::string& prefix, std::int64_t experts) {
  for (auto mapping : FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", experts)) {
    mapping.param_name = prefix + "." + mapping.param_name;
    mapping.weight_name = prefix + "." + mapping.weight_name;
    weights.expert_params_mapping.push_back(std::move(mapping));
  }
}
}
Glm5NextMoE::Glm5NextMoE(ModelWeights& weights, const Glm5NextConfig& config,
    const QuantizationConfig* quant, std::int64_t fused_shared_experts,
    const std::string& prefix, int64_t layer_id, PackageKernels& kernels,
    const at::Device& device, int64_t rank, int64_t tp, std::string_view backend,
    std::optional<c10::cuda::CUDAStream> alt_stream, int64_t ep_size, bool local_shared_experts)
    : alt_stream_(alt_stream), gate_(weights, prefix + ".gate", config.integer("hidden_size"),
          config.integer("n_routed_experts"),
          config.text_config().object().contains("router_fp32") &&
              config.text_config().object().at("router_fp32").boolean() ? at::kFloat : at::kBFloat16,
          device, kernels) {
  config.validate_tensor_parallel_size(tp);
  // The model retains the loader-mapped configuration for every layer.
  const auto* nvfp4 = dynamic_cast<const ModelOptFp4Config*>(quant);
  const bool fp8 = dynamic_cast<const Fp8Config*>(quant) != nullptr;
  if (!fp8 && (!nvfp4 || !nvfp4->is_checkpoint_nvfp4_serialized() || nvfp4->group_size() != 16 ||
      nvfp4->is_layer_excluded(prefix + ".experts")))
    throw std::invalid_argument("GLM MoE requires serialized group-16 NVFP4 or block-FP8 experts");
  if (fp8 && (backend != "flashinfer_trtllm" || fused_shared_experts))
    throw std::invalid_argument("GLM block-FP8 experts require the TRT-LLM runner and a separate shared expert");
  const auto& c = config.text_config().object();
  if (rank < 0 || rank >= tp || !config.is_sparse_layer(layer_id) ||
      c.at("topk_method").string() != "noaux_tc" || c.at("scoring_func").string() != "sigmoid" ||
      c.at("n_group").integer() != 1 || c.at("topk_group").integer() != 1 ||
      c.at("n_shared_experts").integer() > 1 || c.at("swiglu_limit").is_null())
    throw std::invalid_argument("GLM MoE requires noaux_tc single-group sigmoid routing and a supported shared-slot layout");
  const auto shared = fused_shared_experts;
  if (shared != 0 && shared != config.integer("n_shared_experts"))
    throw std::invalid_argument("GLM MoE: invalid resolved shared-expert count");
  if (!shared && config.integer("n_shared_experts")) {
    local_shared_ = local_shared_experts;
    tuning_ = std::make_unique<AutotuneTable>(
        kernels.data("tuning"), std::vector<int>{static_cast<int>(device.index())});
    shared_experts_ = std::make_unique<DenseGatedMlp>(weights, quant,
        prefix + ".shared_experts", config.integer("hidden_size"),
        config.integer("moe_intermediate_size") * config.integer("n_shared_experts"),
        false, kernels, *tuning_, device, local_shared_ ? 0 : rank, local_shared_ ? 1 : tp,
        c.at("swiglu_limit").number());
  }
  if (shared && nvfp4->is_layer_excluded(prefix + ".shared_experts"))
    throw std::invalid_argument("GLM MoE: unquantized shared experts require the separate shared-expert path");
  // Shared-expert fusion is already resolved. The loader remaps its weights
  // into the final expert slot; reduction occurs once after the fused sum.
  MoeRunnerConfig runner;
  if (ep_size > 1 && ((backend != "marlin" && backend != "humming" && backend != "flashinfer_trtllm") || shared))
    throw std::invalid_argument("GLM expert parallelism requires Marlin, Humming or TRT-LLM experts and a separate shared expert");
  const ExpertPartition partition(config.integer("n_routed_experts") + shared,
      ParallelTopology(tp, 1, ep_size), rank);
  runner.num_experts = partition.total;
  runner.num_local_experts = partition.count;
  // TRT-LLM routes over every expert and runs this rank's contiguous block.
  runner.local_expert_offset = partition.first;
  runner.top_k = config.integer("num_experts_per_tok") + shared;
  runner.hidden_size = config.integer("hidden_size");
  runner.intermediate_size_per_partition = config.integer("moe_intermediate_size") / partition.tp_size;
  runner.layer_id = layer_id;
  runner.num_fused_shared_experts = shared;
  runner.routing_method_type = c.contains("routing_method_type")
      ? c.at("routing_method_type").integer() : 2;  // DeepSeekV3.
  runner.swiglu_limit = c.at("swiglu_limit").number();
  runner.routed_scaling_factor = c.at("routed_scaling_factor").number();
  runner.inplace = false;
  TopKConfig routing;
  routing.top_k = runner.top_k;
  routing.scoring_func = "sigmoid";
  routing.use_grouped_topk = true;
  routing.num_expert_group = config.integer("n_group");
  routing.topk_group = config.integer("topk_group");
  routing.renormalize = c.at("norm_topk_prob").boolean();
  routing.shared_experts.num_fused_shared_experts = shared;
  routing.correction_bias = gate_.e_score_correction_bias;
  routing.routed_scaling_factor = runner.routed_scaling_factor;
  // Marlin scales in moe_sum_reduce; bypassed TRT-LLM carries the scaling
  // and shared-slot configuration into its fused router.
  routing.apply_routed_scaling_factor_on_output = modelopt_nvfp4_router_scales_output(backend);
  const auto e = runner.num_local_experts, h = runner.hidden_size, i = runner.intermediate_size_per_partition;
  const auto options = at::TensorOptions().device(device);
  // Marlin's shared quant method owns allocation, in its parameter order. Other
  // runners retain their existing checkpoint bindings, sized to this rank's
  // experts (the TRT-LLM method checks num_local_experts).
  Nvfp4MoeWeights w;
  const auto local = runner.num_local_experts;
  if (backend != "marlin" && !fp8) w = {at::empty({local, 2*i, h/2}, options.dtype(at::kByte)),
      at::empty({local, h, i/2}, options.dtype(at::kByte)),
      at::empty({local, 2*i, h/16}, options.dtype(at::kFloat8_e4m3fn)),
      at::empty({local, h, i/16}, options.dtype(at::kFloat8_e4m3fn)),
      at::empty({local, 2}, options.dtype(at::kFloat)), at::empty({local}, options.dtype(at::kFloat)),
      at::ones({local, 2}, options.dtype(at::kFloat)), at::ones({local}, options.dtype(at::kFloat))};
  int sms = 0, major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device.index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  MoeMethodConfig binding;
  binding.runner_backend = std::string(backend);
  binding.kernels = &kernels; binding.device = device;
  binding.nvfp4 = std::move(w);
  // Marlin modules exist only in packages whose resolved runner is Marlin.
  if (backend == "marlin") binding.marlin = make_marlin_moe_kernels(kernels);
  binding.num_sms = sms;
  binding.supports_bf16_atomic_add = major >= 9;
  experts_ = std::make_unique<FusedMoE>(runner, quant, prefix + ".experts", std::move(binding), partition.mapping(device));
  // The quant method owns the route format (Bypassed for fused TRT-LLM routing).
  routing.output_format = experts_->topk_output_format();
  topk_ = std::make_unique<TopK>(routing, kernels, device);
  if (local_shared_ && backend == "flashinfer_trtllm") {
    routing.output_format = TopKOutputFormat::Standard;
    // Precomputed routing carries the scale the fused router applies.
    routing.apply_routed_scaling_factor_on_output = true;
    standard_topk_ = std::make_unique<TopK>(routing, kernels, device);
  }
  auto& expert = *experts_;
  if (fp8) {
    // Block-FP8: fp32 128x128 scales under the checkpoint's names; activations
    // are quantized per row, so there is no input scale.
    const std::vector<std::pair<std::string, at::Tensor*>> tensors{
        {"w13_weight", &expert.w13_weight}, {"w2_weight", &expert.w2_weight},
        {"w13_weight_scale_inv", &expert.w13_weight_scale}, {"w2_weight_scale_inv", &expert.w2_weight_scale}};
    // The block-FP8 kernel always takes rows [up; gate], weights and scales
    // alike (fp8_flashinfer_trtllm.h).
    glm5_next_register_routed_experts(weights, prefix, tensors, partition.tp_rank, partition.tp_size,
        true, partition.first);
    add_expert_mapping(weights, prefix, runner.num_experts);
    weights.after_loading.push_back([this, &weights, prefix, tensors] {
      experts_->process_weights_after_loading();
      for (auto [suffix, tensor] : tensors)
        weights.parameters.at(prefix + ".experts." + suffix)->data = *tensor;
    });
    return;
  }
  glm5_next_register_routed_experts(weights, prefix, {
      {"w13_weight", &expert.w13_weight}, {"w2_weight", &expert.w2_weight},
      {"w13_weight_scale", &expert.w13_weight_scale}, {"w2_weight_scale", &expert.w2_weight_scale},
      {"w13_weight_scale_2", &expert.w13_weight_scale_2}, {"w2_weight_scale_2", &expert.w2_weight_scale_2}},
      partition.tp_rank, partition.tp_size, expert.load_up_proj_weight_first(), partition.first);
  // Optional input scales are initialized to one; W4A4 consumes them.
  // TRT-LLM experts under expert parallelism read every expert's input scales:
  // every rank reduces the same maximum, so activations quantize as they do
  // with every expert resident.
  if (partition.count != partition.total && backend == "flashinfer_trtllm") {
    input_scales_ = {at::ones({partition.total, 2}, options.dtype(at::kFloat)),
                     at::ones({partition.total}, options.dtype(at::kFloat))};
  }
  for (auto [suffix, tensor, global] : std::vector<std::tuple<std::string, at::Tensor*, at::Tensor*>>{
      {"w13_input_scale", &expert.w13_input_scale, &input_scales_.first},
      {"w2_input_scale", &expert.w2_input_scale, &input_scales_.second}}) {
    const auto name = prefix + ".experts." + suffix;
    const auto first = global->defined() ? 0 : partition.first;
    weights.add(name, global->defined() ? *global : *tensor, {}, false);
    weights.expert_weight_loaders[name] = [partition, first](Parameter& p, const at::Tensor& s,
        const std::string& shard, int64_t id) { FusedMoE::weight_loader(p, s, shard, id, first, partition.tp_rank, partition.tp_size); };
  }
  add_expert_mapping(weights, prefix, runner.num_experts);
  weights.after_loading.push_back([this, &weights, prefix] {
    if (input_scales_.first.defined()) {
      // The methods reduce these with max(); the global maximum is the same
      // on every expert rank.
      experts_->w13_input_scale.fill_(input_scales_.first.max());
      experts_->w2_input_scale.fill_(input_scales_.second.max());
    }
    experts_->process_weights_after_loading();
    // named_parameters retains aliases to processed storage, never a second
    // checkpoint-layout copy of all experts.
    for (auto [suffix, tensor] : std::vector<std::pair<std::string, at::Tensor*>>{
        {"w13_weight", &experts_->w13_weight}, {"w2_weight", &experts_->w2_weight},
        {"w13_weight_scale", &experts_->w13_weight_scale}, {"w2_weight_scale", &experts_->w2_weight_scale},
        {"w13_weight_scale_2", &experts_->w13_weight_scale_2}, {"w2_weight_scale_2", &experts_->w2_weight_scale_2}})
      weights.parameters.at(prefix + ".experts." + suffix)->data = *tensor;
  });
}
StandardTopKOutput Glm5NextMoE::route(const at::Tensor& x, std::optional<int64_t> live) const {
  return topk_->forward(x, gate_.forward(x), live);
}
at::Tensor Glm5NextMoE::routed(const at::Tensor& x) {
  return experts_->forward(x, topk_->forward_output(x, gate_.forward(x)));
}
bool Glm5NextMoE::prequantizes() const {
  if (!standard_topk_) return false;
  const auto* method = &experts_->quant_method();
  return dynamic_cast<const ModelOptNvFp4TrtllmMoEMethod*>(method) ||
      dynamic_cast<const Fp8BlockFlashinferTrtllmMoEMethod*>(method);
}
bool Glm5NextMoE::scales_by_group() const {
  return standard_topk_ && dynamic_cast<const Fp8BlockFlashinferTrtllmMoEMethod*>(&experts_->quant_method());
}
Glm5NextMoE::Prequantized Glm5NextMoE::prequantize(const at::Tensor& x, bool scales_by_group) const {
  const auto picked = standard_topk_->forward(x, gate_.forward(x));
  // The router's FP32 weights go to the experts' finalize as they are.
  if (auto* fp8 = dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod*>(&experts_->quant_method())) {
    auto [values, scales] = fp8->quantize_rows(x, scales_by_group);
    return {values, scales, picked.topk_ids, picked.topk_weights, scales_by_group};
  }
  if (scales_by_group) throw std::logic_error("GLM MoE: only FP8 block scales come by group");
  // One input scale per layer, the same on every rank (input_scales_): a row
  // quantizes as it would after the gather.
  auto parts = experts_->prequantize_rows(x);
  if (parts.size() != 2) throw std::logic_error("GLM MoE prequantized rows need values and scales");
  return {parts[0], parts[1], picked.topk_ids, picked.topk_weights};
}
std::int64_t Glm5NextMoE::experts_per_rank() const {
  const auto& c = experts_->config();
  return local_shared_ && c.num_local_experts > 0 && c.num_experts % c.num_local_experts == 0 ? c.num_local_experts : 0;
}
at::Tensor Glm5NextMoE::forward_prequantized(const Prequantized& rows, const at::Tensor& given) {
  if (auto* fp8 = dynamic_cast<Fp8BlockFlashinferTrtllmMoEMethod*>(&experts_->quant_method()))
    return fp8->run_routed_prequantized(*experts_, rows.values, rows.scales, rows.ids, rows.weights, given,
                                        rows.scales_by_group);
  const auto total = rows.values.size(0);
  const auto placeholder = at::empty({total, rows.values.size(1) * 2},
                                     rows.values.options().dtype(at::kBFloat16));
  prequantized_moe_rows() = {placeholder.data_ptr(), total, {rows.values, rows.scales}, given};
  auto output = experts_->forward(placeholder, StandardTopKOutput{rows.weights, rows.ids, {}});
  if (prequantized_moe_rows().input != nullptr) {
    prequantized_moe_rows() = {};
    throw std::logic_error("GLM MoE: the experts did not take the prequantized rows");
  }
  return output;
}
at::Tensor Glm5NextMoE::forward(const at::Tensor& x, std::optional<int64_t> live) {
  // In capture mode (warm-up and capture of a non-breakable graph), with an
  // alt stream and an unfused shared expert, forward_normal_dual_stream;
  // otherwise forward_normal.
  if (alt_stream_ && shared_experts_ && x.size(0) > 0 && get_is_capture_mode() &&
      !BreakableCudaGraph::active())
    return forward_normal_dual_stream(x, live);
  // forward_normal computes the shared branch before routed experts and adds
  // rank-local outputs before the decoder's single TP reduction.
  auto shared = shared_experts_ ? shared_experts_->forward(x) : at::Tensor();
  auto output = experts_->forward(x, topk_->forward_output(x, gate_.forward(x), live));
  return shared.defined() ? output + shared : output;
}
at::Tensor Glm5NextMoE::forward_normal_dual_stream(const at::Tensor& x,
    std::optional<int64_t> live) {
  // Issue order: router and routed experts on the main stream, then the shared
  // expert on the alt stream, joined before the finalize.
  const auto current = c10::cuda::getCurrentCUDAStream(x.device().index());
  at::cuda::CUDAEvent fork;
  fork.record(current);
  fork.block(*alt_stream_);
  auto topk = topk_->forward_output(x, gate_.forward(x), live);
  // SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS default.
  constexpr int64_t kDeferredFinalizeMaxTokens = 192;
  const bool deferred = std::holds_alternative<BypassedTopKOutput>(topk) &&
      experts_->supports_deferred_finalize() && x.size(0) <= kDeferredFinalizeMaxTokens;
  DeferredFinalizeOutput unfinalized;
  at::Tensor routed;
  if (deferred) unfinalized = experts_->forward_deferred_finalize(x, topk);
  else routed = experts_->forward(x, topk);
  at::Tensor shared;
  {
    c10::cuda::CUDAStreamGuard guard(*alt_stream_);
    shared = shared_experts_->forward(x);
  }
  at::cuda::CUDAEvent join;
  join.record(*alt_stream_);
  join.block(current);
  // finalize_flashinfer_trtllm_deferred_output adds the shared output in
  // moe_finalize_fuse_shared; otherwise the routed and shared sum.
  return deferred ? experts_->finalize_deferred(unfinalized, shared) : routed + shared;
}
} // namespace qvac_grid
