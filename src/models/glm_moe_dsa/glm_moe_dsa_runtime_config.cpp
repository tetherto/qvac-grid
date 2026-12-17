#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_config.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_seams.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/distributed/parallel_topology.h"

#include <cuda_runtime_api.h>

#include <initializer_list>
#include <stdexcept>

namespace qvac_grid {
namespace {
void choice(std::string_view flag, const std::string& value,
            std::initializer_list<std::string_view> supported) {
  if (value.empty() || value == "auto") return;
  for (auto name : supported) if (value == name) return;
  throw std::invalid_argument("GlmMoeDsaForCausalLM: " + std::string(flag) + " " + value +
                              " is not implemented");
}
}  // namespace

void validate_glm_moe_dsa_backend_args(const RuntimeBackendArgs& a) {
  choice("--kv-cache-dtype", a.kv_cache_dtype, {"bf16", "bfloat16", "fp8_e4m3"});
  choice("--attention-backend", a.attention_backend, {"dsa"});
  choice("--prefill-attention-backend", a.prefill_attention_backend, {"dsa"});
  choice("--decode-attention-backend", a.decode_attention_backend, {"dsa"});
  choice("--moe-runner-backend", a.moe_runner_backend, {"flashinfer_trtllm"});
  choice("--speculative-moe-runner-backend", a.speculative_moe_runner_backend, {"flashinfer_trtllm"});
  choice("--quantization", a.quantization, {"fp8"});
  choice("--sampling-backend", a.sampling_backend, {"flashinfer", "pytorch"});
  (void)validate_fp8_gemm_runner_backend(a.fp8_gemm_backend);
  choice("--fp8-gemm-backend", a.fp8_gemm_backend, {"deep_gemm"});
  for (const auto* value : {&a.linear_attn_backend, &a.linear_attn_decode_backend,
                            &a.linear_attn_prefill_backend, &a.linear_attn_verify_backend,
                            &a.mamba_ssm_dtype, &a.fp4_gemm_backend})
    if (!value->empty() && *value != "auto" && *value != "triton")
      throw std::invalid_argument("GlmMoeDsaForCausalLM has no linear-attention/FP4 layers: " + *value);
  // DSA is not a deterministic attention backend.
  if (a.enable_deterministic_inference)
    throw std::invalid_argument("GlmMoeDsaForCausalLM (DSA) does not support --enable-deterministic-inference");
  if (a.page_size < 0) throw std::invalid_argument("--page-size must be positive");
}

GlmMoeDsaRuntimeConfig resolve_glm_moe_dsa_runtime_config(const GlmMoeDsaConfig& config,
                                                          const ModelRuntimeContext& context) {
  validate_glm_moe_dsa_backend_args(context.backend);
  context.parallel.validate_common();
  if (context.parallel.pp_size != 1 || context.parallel.dp_size != 1 ||
      context.parallel.cp_size != 1)
    throw std::invalid_argument("GlmMoeDsaForCausalLM requires pipeline, replica and context parallel sizes of one");
  // Expert parallelism subdivides the TP group: contiguous routed-expert
  // blocks per expert rank, each expert's intermediate width over TP / EP.
  // Under attention DP it acts on the gathered rows: the TP sum that returns
  // the rows to their shards also sums the expert ranks.
  if (context.parallel.ep_size > 1 && config.n_routed_experts % context.parallel.ep_size)
    throw std::invalid_argument("GlmMoeDsaForCausalLM routed expert count must be divisible by --ep-size");
  config.validate_tensor_parallel_size(context.parallel.tp_size);
  // Attention DP (--attn-dp-size): heads shard over attention TP
  // (tp_size / attn_dp_size); dense layers and the shared expert stay TP,
  // routed experts TP / EP.
  const ParallelTopology topology(context.parallel.tp_size, context.parallel.attn_dp_size,
                                  context.parallel.ep_size);
  config.validate_tensor_parallel_size(topology.attn_tp_size());
  GlmMoeDsaRuntimeConfig result;
  result.context_length = context.max_sequence_length ? context.max_sequence_length
                                                      : config.max_position_embeddings;
  if (result.context_length <= 0 || result.context_length > config.max_position_embeddings)
    throw std::invalid_argument("GlmMoeDsaForCausalLM context length exceeds max_position_embeddings");
  // The sparse attention kernels use 64-token pages.
  if (context.backend.page_size && context.backend.page_size != result.page_size)
    throw std::invalid_argument("GlmMoeDsaForCausalLM DSA requires --page-size 64");
  result.dense_prefill_kv_len_threshold = config.index_topk;
  // shared_experts_fusion_disable_reason: GlmMoeDsaForCausalLM matches
  // fused_shared_experts_architecture; the allow-list is 256 routed experts
  // (384 only for Quark checkpoints) with one shared expert, on CUDA >= 8.0.
  // The NEXTN class (DeepseekV3ForCausalLMNextN's name) never fuses.
  // _deepseek_moe_quant_resolution: the FlashInfer TRT-LLM MoE runner sets
  // --disable-shared-experts-fusion, so the shared expert stays unfused (the
  // mapping, parameters and TopK also support num_fused_shared_experts = 1).
  result.num_fused_shared_experts = 0;
  result.draft_num_fused_shared_experts = 0;
  if (!context.speculative_algorithm.empty() && context.speculative_algorithm != "none") {
    if (context.speculative_algorithm != "EAGLE")
      throw std::invalid_argument("GlmMoeDsaForCausalLM supports --speculative-algorithm NEXTN/EAGLE only");
    if (!config.num_nextn_predict_layers)
      throw std::invalid_argument("GlmMoeDsaForCausalLM NEXTN needs the checkpoint's NEXTN layer");
    if (context.speculative_eagle_topk != 1)
      throw std::invalid_argument("GlmMoeDsaForCausalLM NEXTN supports --speculative-eagle-topk 1 only");
    if (context.speculative_num_draft_tokens != context.speculative_num_steps + 1)
      throw std::invalid_argument("GlmMoeDsaForCausalLM NEXTN needs steps + 1 draft tokens");
    result.speculative_width = context.speculative_num_draft_tokens;
  }
  // _flashinfer_allreduce_fusion_auto_enable requires no DP attention: its
  // MLP output is reduce-scattered (or scattered) to the DP shards.
  result.flashinfer_allreduce_fusion = context.parallel.tp_size > 1 &&
      topology.attn_dp_size() == 1 && !context.backend.enforce_disable_flashinfer_allreduce_fusion;
  return result;
}

void resolve_glm_moe_dsa_device_config(GlmMoeDsaRuntimeConfig& result, const GlmMoeDsaConfig&,
    const RuntimeBackendArgs& args, int major, int minor) {
  validate_glm_moe_dsa_backend_args(args);
  const CudaBackendDomain device{major, minor, CUDART_VERSION};
  const int capability = major * 10 + minor;
  // _dsa_kv_cache_dtype_default + _dsa_split_backend_resolution (no sinks,
  // no HiSparse): SM10x -> fp8_e4m3 KV, trtllm prefill and decode.
  const auto dsa = resolve_dsa_backend_defaults(args.kv_cache_dtype, device);
  result.kv_cache_dtype = dsa.kv_dtype;
  result.dsa_prefill_backend = dsa.prefill;
  result.dsa_decode_backend = dsa.decode;
  // _deepseek_moe_quant_resolution on SM100: fp8 -> flashinfer_trtllm.
  result.moe_runner_backend = resolve_sm100_family_moe_runner_backend(
      "fp8", "none", args.moe_runner_backend, capability);
  if (result.moe_runner_backend != "flashinfer_trtllm")
    throw std::invalid_argument("GlmMoeDsaForCausalLM: --moe-runner-backend " +
        result.moe_runner_backend + " resolves to an unimplemented FP8 MoE runner on sm" +
        std::to_string(capability) + " (only flashinfer_trtllm is implemented)");
  result.fp8_gemm_backend = validate_fp8_gemm_runner_backend(args.fp8_gemm_backend);
  // _flashinfer_allreduce_fusion_auto_enable covers SM90 and SM10x only.
  if (major != 9 && major != 10) result.flashinfer_allreduce_fusion = false;
  result.flashinfer_allreduce_fusion_mnnvl = result.flashinfer_allreduce_fusion && major == 10;
}

DsaKvPoolDescriptor glm_moe_dsa_kv_pool_descriptor(const GlmMoeDsaAttentionSettings& settings,
    std::vector<std::int64_t> layer_ids, std::vector<bool> skip_topk) {
  if (layer_ids.size() != skip_topk.size() || layer_ids.empty())
    throw std::invalid_argument("GlmMoeDsa DSA pool needs one skip_topk flag per layer");
  const auto& g = settings.geometry;
  DsaKvPoolDescriptor d;
  d.page_size = settings.page_size;
  d.kv_lora_rank = g.kv_lora_rank;
  d.qk_rope_head_dim = g.qk_rope_head_dim;
  d.index_head_dim = g.index_head_dim;
  d.index_kpool = 1;
  d.index_kpool_compress = false;
  d.tail_extra_slots = 0;
  d.dtype = settings.kv_cache_dtype == "fp8_e4m3" ? at::kFloat8_e4m3fn : at::kBFloat16;
  d.layer_ids = std::move(layer_ids);
  d.skip_topk_layers = std::move(skip_topk);
  return d;
}

}  // namespace qvac_grid
