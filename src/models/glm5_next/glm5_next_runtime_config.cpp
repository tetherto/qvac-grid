#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/layers/moe/method_config.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <initializer_list>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
void choice(std::string_view flag, const std::string& value,
            std::initializer_list<std::string_view> supported) {
  if (value.empty() || value == "auto") return;
  for (auto name : supported) if (value == name) return;
  throw std::invalid_argument("GLM plain serving: " + std::string(flag) + " " + value + " is not yet supported");
}
bool is_block_fp8(const Glm5NextConfig& config) {
  const auto& quant = config.quantization_config();
  if (!quant.is_object()) return false;
  const auto method = quant.object().find("quant_method");
  return method != quant.object().end() && !method->second.is_null() && method->second.string() == "fp8";
}
}
void validate_glm5_next_backend_args(const RuntimeBackendArgs& a) {
  choice("--kv-cache-dtype", a.kv_cache_dtype, {"bf16", "bfloat16", "fp8_e4m3"});
  choice("--attention-backend", a.attention_backend, {"dsa"});
  // These flags describe the hybrid wrapper, not DSA's internal split.
  choice("--prefill-attention-backend", a.prefill_attention_backend, {"dsa"});
  choice("--decode-attention-backend", a.decode_attention_backend, {"dsa"});
  choice("--linear-attn-backend", a.linear_attn_backend, {"triton"});
  choice("--linear-attn-prefill-backend", a.linear_attn_prefill_backend, {"triton", "flashinfer"});
  choice("--linear-attn-decode-backend", a.linear_attn_decode_backend, {"triton"});
  choice("--linear-attn-verify-backend", a.linear_attn_verify_backend, {"triton", "nv_cutedsl"});
  choice("--fp4-gemm-backend", a.fp4_gemm_backend, {"marlin", "flashinfer_cutedsl"});
  choice("--fp8-gemm-backend", a.fp8_gemm_backend, {});
  choice("--moe-runner-backend", a.moe_runner_backend, {"marlin", "humming", "flashinfer_trtllm"});
  if (a.enforce_disable_flashinfer_allreduce_fusion)
    throw std::invalid_argument("GLM --enforce-disable-flashinfer-allreduce-fusion is not supported");
  choice("--quantization", a.quantization, {"modelopt_fp4", "fp8"});
  choice("--sampling-backend", a.sampling_backend, {"flashinfer", "pytorch"});
  choice("--mamba-ssm-dtype", a.mamba_ssm_dtype, {"float32"});
  if (a.enable_deterministic_inference)
    throw std::invalid_argument("GLM DSA does not support --enable-deterministic-inference");
  if (a.page_size < 0 || a.mamba_track_interval < 0 || a.max_mamba_cache_size < 0 ||
      !(a.mamba_full_memory_ratio >= 0 && a.mamba_full_memory_ratio <= 1))
    throw std::invalid_argument("GLM pool sizes and Mamba memory ratio are invalid");
}
std::int64_t glm5_next_page_size(const Glm5NextConfig& config) {
  const auto& text = config.text_config().object();
  const auto pool = text.find("index_kpool");
  const auto factor = pool == text.end() ? 1 : pool->second.integer();
  if (factor <= 0) throw std::invalid_argument("GLM index_kpool must be positive");
  // Model override: pooled DSA uses 64 physical rows/page.
  return 64 * factor;
}

LinearAttnBackends resolve_glm5_next_kda_backends(const Glm5NextConfig& config,
    const RuntimeBackendArgs& args, int major, int minor, bool speculative) {
  const auto value = [](const std::string& s) { return s == "auto" ? std::string{} : s; };
  LinearAttnBackendOptions options;
  options.backend = value(args.linear_attn_backend);
  if (options.backend.empty()) options.backend = "triton";
  options.decode = value(args.linear_attn_decode_backend);
  options.prefill = value(args.linear_attn_prefill_backend);
  options.verify = value(args.linear_attn_verify_backend);
  // Speculative decoding on SM100 verifies with nv_cutedsl by default.
  if (speculative && options.verify.empty() &&
      CudaBackendDomain{major, minor, CUDART_VERSION}.is_sm100())
    options.verify = "nv_cutedsl";
  const auto& linear = config.text_config().object().at("linear_attn_config").object();
  const auto lower = linear.find("gate_lower_bound");
  const bool safe = lower != linear.end() && !lower->second.is_null();
  auto result = resolve_linear_attn_backends(options, flashinfer_kda_prefill_default(options,
      {major, minor, true, safe, args.enable_deterministic_inference, false, false}));
  if (result.decode != "triton" || (result.verify != "triton" && result.verify != "nv_cutedsl") ||
      (result.prefill != "triton" && result.prefill != "flashinfer"))
    throw std::invalid_argument("GLM KDA backend is not implemented");
  if (result.prefill == "flashinfer" && !safe)
    throw std::invalid_argument("FlashInfer KDA prefill requires a safe-gate lower bound");
  return result;
}
void resolve_glm5_next_device_config(Glm5NextRuntimeConfig& result,
    const Glm5NextConfig& config, const RuntimeBackendArgs& args, int major, int minor) {
  validate_glm5_next_backend_args(args);
  const CudaBackendDomain device{major, minor, CUDART_VERSION};
  const int capability = major * 10 + minor;
  // Glm5NextForConditionalGeneration resolves backends as a DeepSeek-family
  // architecture.
  result.fp4_gemm_backend = resolve_fp4_gemm_backend(args.fp4_gemm_backend, capability);
  const bool fp8 = is_block_fp8(config);
  const std::string quantization = fp8 ? "fp8" : "modelopt_fp4";
  if (!args.quantization.empty() && args.quantization != quantization)
    throw std::invalid_argument("GLM --quantization " + args.quantization + " differs from the checkpoint's " + quantization);
  result.moe_runner_backend = resolve_moe_runner_backend(quantization, false,
      resolve_sm100_family_moe_runner_backend(quantization, "none",
          args.moe_runner_backend, capability), capability);
  if (!fp8) validate_modelopt_nvfp4_backends(result.fp4_gemm_backend, result.moe_runner_backend, device);
  else if (!device.is_sm100() || result.moe_runner_backend != "flashinfer_trtllm")
    throw std::invalid_argument("GLM block-FP8 checkpoints require flashinfer_trtllm experts on SM100/SM103");
  const auto dsa = resolve_pooled_dsa_backend_defaults(args.kv_cache_dtype, device);
  validate_pooled_dsa_backends(dsa);
  result.kv_dtype = dsa.kv_dtype;
  result.dsa_prefill_backend = dsa.prefill;
  result.dsa_decode_backend = result.pooled_tail_backend = dsa.decode;
  const auto kda = resolve_glm5_next_kda_backends(config, args, major, minor,
      result.speculative_width > 0);
  result.linear_prefill_backend = kda.prefill;
  result.linear_decode_backend = kda.decode;
  result.linear_verify_backend = kda.verify;
}
Glm5NextRuntimeConfig resolve_glm5_next_runtime_config(
    const Glm5NextConfig& config, const ModelRuntimeContext& context) {
  validate_glm5_next_backend_args(context.backend);
  // Both the frontend coordinator and each rank resolve this geometry.
  // Their launch/construction boundaries validate their different device lists.
  context.parallel.validate_common();
  if (context.parallel.pp_size != 1 || context.parallel.dp_size != 1 ||
      context.parallel.cp_size != 1)
    throw std::invalid_argument("GLM requires pipeline, replica and context parallel sizes of one");
  if (context.parallel.ep_size > 1 && context.parallel.attn_dp_size == 1)
    throw std::invalid_argument("GLM expert parallelism requires --enable-dp-attention");
  if (context.parallel.ep_size > 1 && (config.text_config().at("n_routed_experts").is_null() ||
      config.integer("n_routed_experts") % context.parallel.ep_size))
    throw std::invalid_argument("GLM routed expert count must be divisible by --ep-size");
  config.validate_tensor_parallel_size(context.parallel.tp_size);
  const ParallelTopology topology(context.parallel.tp_size, context.parallel.attn_dp_size,
      context.parallel.ep_size);
  config.validate_tensor_parallel_size(topology.attn_tp_size());
  Glm5NextRuntimeConfig result;
  if (context.speculative_algorithm == "DFLASH") {
    // The shared launch hook resolved the block size into the draft-token
    // count; the target reserves that verify width.
    if (context.speculative_num_draft_tokens <= 0)
      throw std::invalid_argument("GLM DFLASH requires the resolved draft block size");
    result.speculative_width = context.speculative_num_draft_tokens;
    result.external_draft = true;
  } else if (!context.speculative_algorithm.empty() && context.speculative_algorithm != "none") {
    if (context.speculative_algorithm != "EAGLE")
      throw std::invalid_argument("GLM supports --speculative-algorithm NEXTN/EAGLE/DFLASH only");
    if (context.speculative_eagle_topk != 1)
      throw std::invalid_argument("GLM --speculative-eagle-topk requires 1; draft trees are unsupported");
    if (context.speculative_num_steps < 2 ||
        context.speculative_num_draft_tokens != context.speculative_num_steps + 1)
      throw std::invalid_argument("GLM --speculative-num-steps requires at least 2 and steps + 1 draft tokens");
    if (config.integer("num_nextn_predict_layers") != 1)
      throw std::invalid_argument("GLM NEXTN requires one checkpoint draft layer");
    result.speculative_width = context.speculative_num_draft_tokens;
  }
  if (context.backend.enable_linear_replayssm_spec) {
    const auto len = context.backend.linear_replayssm_cache_len;
    if (result.speculative_width <= 0 || len < std::max<int64_t>(16, result.speculative_width) ||
        (len & (len - 1)) != 0)
      throw std::invalid_argument("KDA speculative replay requires a linear verify window and a "
          "power-of-two --linear-replayssm-cache-len of at least 16 covering that window");
    result.replayssm_spec_cache_len = len;
  }
  result.context_length = context.max_sequence_length ? context.max_sequence_length : config.integer("max_position_embeddings");
  if (result.context_length <= 0 || result.context_length > config.integer("max_position_embeddings"))
    throw std::invalid_argument("GLM context length exceeds checkpoint limits");
  const auto& text = config.text_config().object();
  result.page_size = glm5_next_page_size(config);
  result.index_page_size = 64;
  if (context.backend.page_size && context.backend.page_size != result.page_size)
    throw std::invalid_argument("GLM --page-size must equal 64 * checkpoint index_kpool");
  result.dsa_layers = config.full_attention_layer_ids();
  result.kda_layers = config.linear_layer_ids();
  const auto& linear = text.at("linear_attn_config").object();
  result.local_attention_heads = config.integer("num_attention_heads") / topology.attn_tp_size();
  result.local_linear_heads = linear.at("num_heads").integer() / topology.attn_tp_size();
  result.linear_head_dim = linear.at("head_dim").integer();
  result.convolution_length = linear.at("short_conv_kernel_size").integer() - 1;
  result.mamba_track_interval = context.backend.mamba_track_interval ? context.backend.mamba_track_interval : std::lcm<std::int64_t>(64,result.page_size);
  if (result.mamba_track_interval % std::lcm<std::int64_t>(64,result.page_size))
    throw std::invalid_argument("GLM --mamba-track-interval must align with KDA chunks and DSA pages");
  result.mamba_extra_buffer =
      resolved_mamba_cache_strategy(context.backend.mamba_radix_cache_strategy,
                                    context.backend.mamba_scheduler_strategy,
                                    !context.enable_radix_cache) != MambaCacheStrategy::NoBuffer;
  return result;
}
}  // namespace qvac_grid
