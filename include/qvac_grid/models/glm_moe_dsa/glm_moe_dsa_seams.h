#pragma once

// What the GlmMoeDsaForCausalLM model (GLM-5.3) hands to the shared kernel
// layers, as rank-local, checkpoint-derived geometry; kernels come from the
// selected package (PackageKernels, kernel_dispatch.json).
//
// - Dense block-FP8 projections are shared LinearBase instances built with the
//   checkpoint's Fp8Config. Where the package's kernel_dispatch "block_fp8_gemm"
//   takes UE8M0 scales, Fp8LinearMethod requantizes the weights at load and runs
//   DeepGEMM. Ordering: kv_b_proj's dequantization into W_KC/W_VC reads the
//   checkpoint's fp32 scales, so it runs before any
//   process_weights_after_loading.
// - DSA attention (glm_moe_dsa_attention.cpp) runs the shared DSATokenToKVPool
//   (raw FP8 rows with the RoPE tail), DsaAttentionBackend, DsaIndexer and
//   TopkV2Ops. The model owns the projections, norms, absorption and the top-k
//   carried across layers that share it; RoPE is applied by the backend and the
//   indexer. GlmMoeDsaDsaRuntime holds what exists only after startup phases:
//   the per-rank top-k ops (before loading) and the pool (after profiling).
// - make_glm_moe_dsa_experts (glm_moe_dsa_moe.cpp) returns a shared FusedMoE
//   over the layer's tensors. The model owns the router GEMM, the TopK config
//   (Bypassed), the unfused shared expert and the TP reduction.

#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/topk.h"
#include "qvac_grid/layers/linear/linear.h"

#include <ATen/ATen.h>

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {

class AttentionBackend;
class AutotuneTable;
class DSATokenToKVPool;
class PackageKernels;
class RequestToTokenPool;
class RotaryEmbedding;
class TopkV2Ops;
struct ForwardBatch;

// Late-bound per-rank DSA state shared by the backend and every layer.
struct GlmMoeDsaDsaRuntime {
  std::shared_ptr<TopkV2Ops> topk;   // before weights load
  DSATokenToKVPool* pool = nullptr;  // after the memory profile
};

// Rank-local geometry shared by the seams; all values come from config.json
// and --tp-size.
struct GlmMoeDsaGeometry {
  std::int64_t hidden_size = 0, tp_rank = 0, tp_size = 1;
  std::int64_t num_heads = 0, local_heads = 0;
  std::int64_t q_lora_rank = 0, kv_lora_rank = 0;
  std::int64_t qk_nope_head_dim = 0, qk_rope_head_dim = 0, v_head_dim = 0;
  double softmax_scale = 0;              // (qk_nope + qk_rope) ** -0.5
  double rms_norm_eps = 0;
  bool rope_is_neox = false;             // not rope_interleave
  std::int64_t index_n_heads = 0, index_head_dim = 0, index_topk = 0;
  bool indexer_rope_is_neox = false;     // not indexer_rope_interleave
  std::array<std::int64_t, 2> weight_block_size{0, 0};
};

// ---- (b) DSA --------------------------------------------------------------

// Resolved DSA settings for one runner (target or NEXTN draft).
struct GlmMoeDsaAttentionSettings {
  GlmMoeDsaGeometry geometry;
  std::string kv_cache_dtype;             // "fp8_e4m3" | "bfloat16"
  std::string prefill_backend, decode_backend;  // _dsa_split_backend_resolution
  std::int64_t page_size = 0;
  // Dense MHA prefill up to this KV length (index_topk by default).
  std::int64_t dense_prefill_kv_len_threshold = 0;
  std::int64_t max_queries = 0;           // largest token count of one forward
  bool use_gdc = false;                   // is_arch_support_pdl()
  bool is_draft = false;
  // EAGLE verify width (steps + 1); 0 without speculation.
  std::int64_t speculative_width = 0;
  // index_share_for_mtp_iteration: the NEXTN layer reuses the target's
  // top-k carry instead of running its indexer when one is available.
  bool index_share_for_mtp_iteration = false;
  // dsa_backend's process-wide TRT-LLM workspace, shared by target and draft.
  at::Tensor trtllm_workspace;
  std::shared_ptr<GlmMoeDsaDsaRuntime> runtime;
};

// Storage geometry for the DSA pool (raw [kv_lora | rope] rows and unpooled
// index keys) of the given global layer ids; skip_topk[i] marks a layer that
// reuses the previous layer's top-k and stores no index keys
// (dsa_skip_topk_layers).
[[nodiscard]] DsaKvPoolDescriptor glm_moe_dsa_kv_pool_descriptor(
    const GlmMoeDsaAttentionSettings&, std::vector<std::int64_t> layer_ids,
    std::vector<bool> skip_topk);

[[nodiscard]] std::unique_ptr<AttentionBackend> make_glm_moe_dsa_attention_backend(
    const GlmMoeDsaAttentionSettings&, DSATokenToKVPool&, RequestToTokenPool&,
    const PackageKernels&);

// One layer's MLA inputs, produced by the model (DeepseekV2AttentionMLA
// forward_absorb_prepare up to, excluding, RoPE).
struct GlmMoeDsaMlaInputs {
  at::Tensor hidden;     // [T, hidden] layer input (indexer x)
  at::Tensor positions;  // [T] int64
  at::Tensor q_lora;     // [T, q_lora_rank], q_a_layernorm applied
  at::Tensor q;          // [T, local_heads, qk_nope + qk_rope], q_b_proj output
  at::Tensor kv_c;       // [T, kv_lora_rank], kv_a_layernorm applied
  at::Tensor k_pe;       // [T, qk_rope], not rotated
};
// Loaded weights the attention core reads (owned by GlmMoeDsaParameters).
struct GlmMoeDsaMlaWeights {
  const at::Tensor* w_kc = nullptr;    // [local_heads, qk_nope, kv_lora] BF16
  const at::Tensor* w_vc = nullptr;    // [local_heads, kv_lora, v_head] BF16
  const LinearBase* kv_b_proj = nullptr;  // MHA (dense prefill) expansion
};
struct GlmMoeDsaIndexerWeights {
  const LinearBase* wq_b = nullptr;             // [q_lora -> n_heads * head_dim] FP8
  const LinearBase* wk_weights_proj = nullptr;  // [hidden -> head_dim + n_heads] BF16
  const at::Tensor* k_norm_weight = nullptr;    // LayerNorm, fp32
  const at::Tensor* k_norm_bias = nullptr;
};
struct GlmMoeDsaLayerSpec {
  std::int64_t layer_id = 0;     // global id in the pool's layer list
  bool skip_topk = false;        // reuse the carried top-k
  bool next_skip_topk = false;   // the next layer reuses this layer's top-k
  bool is_nextn = false;
};

class GlmMoeDsaLayerAttention {
 public:
  virtual ~GlmMoeDsaLayerAttention() = default;
  // Attention output before o_proj: [T, local_heads * v_head_dim] BF16.
  // topk_carry is the IndexTopKShareState carry: read when the layer
  // skips top-k, (re)written when it owns an indexer.
  [[nodiscard]] virtual at::Tensor forward(const GlmMoeDsaMlaInputs&, ForwardBatch&,
                                           at::Tensor& topk_carry) = 0;
};

// `indexer` is set iff the layer owns one (target full layers and NEXTN).
// `rope` is the MLA rotary table (get_rope, is_neox = not rope_interleave);
// the indexer's own table follows indexer_rope_interleave.
[[nodiscard]] std::unique_ptr<GlmMoeDsaLayerAttention> make_glm_moe_dsa_layer_attention(
    const GlmMoeDsaAttentionSettings&, const GlmMoeDsaLayerSpec&, GlmMoeDsaMlaWeights,
    std::optional<GlmMoeDsaIndexerWeights> indexer, std::shared_ptr<RotaryEmbedding> rope,
    const PackageKernels&);

// ---- (c) MoE --------------------------------------------------------------

// The layer's FusedMoE-layout logical tensors (TP-sharded on the
// intermediate dimension): FP8 e4m3 weights and fp32 [128, 128] block scales,
// experts = n_routed + num_fused_shared (the shared expert in the last slot).
// w13 rows follow FusedMoE._weight_loader_impl for the resolved runner:
// [up; gate] for flashinfer_trtllm ("w31"), [gate; up] otherwise.
struct GlmMoeDsaExpertWeights {
  at::Tensor w13_weight;            // [E, 2 * I/tp, hidden]
  at::Tensor w13_weight_scale_inv;  // [E, ceil(2 * I/tp / bn), ceil(hidden / bk)]
  at::Tensor w2_weight;             // [E, hidden, I/tp]
  at::Tensor w2_weight_scale_inv;   // [E, ceil(hidden / bn), ceil(I/tp / bk)]
  // ModelOpt NVFP4 (spec.nvfp4): w13/w2_weight packed e2m1 [E, rows, cols/2],
  // w13/w2_weight_scale_inv the FP8 scales per 16 elements [E, rows, cols/16],
  // and the per-tensor scales below. With spec.bf16_experts the weights are
  // BF16 [E, rows, cols] without scales.
  at::Tensor w13_weight_scale_2, w2_weight_scale_2;  // [E, 2], [E]
  at::Tensor w13_input_scale, w2_input_scale;        // every expert's: [experts, 2], [experts]
};
struct GlmMoeDsaMoeSpec {
  std::int64_t layer_id = 0;
  bool is_nextn = false;
  std::int64_t tp_rank = 0, tp_size = 1;
  std::int64_t ep_size = 1;  // MoE expert parallelism over the TP group
  std::int64_t hidden_size = 0, moe_intermediate_size = 0;  // global intermediate
  std::int64_t n_routed_experts = 0, num_fused_shared_experts = 0;
  std::int64_t top_k = 0;  // routed top-k (fused shared slot excluded)
  std::int64_t n_group = 1, topk_group = 1;
  bool renormalize = true;
  double routed_scaling_factor = 1;
  std::array<std::int64_t, 2> weight_block_size{0, 0};
  std::string moe_runner_backend;  // resolved (flashinfer_trtllm on SM10x)
  // DeepSeekV3 routing (routing_method_type 2), sigmoid noaux_tc scoring.
  std::int64_t routing_method_type = 2;
  // ModelOpt NVFP4 routed experts through `quant_config` (the checkpoint's
  // ModelOptMixedPrecisionConfig); BF16 experts (an NVFP4 checkpoint's
  // NEXTN layer) requantized to block-FP8 for the block-FP8 method.
  bool nvfp4 = false, bf16_experts = false;
  const QuantizationConfig* quant_config = nullptr;
};

// The returned FusedMoE owns its quant method and processed storage; the
// model calls experts->forward(hidden, topk(hidden, router_logits)) and
// reduces the rank-partial result (plus the unfused shared expert) once.
// `routing` arrives filled from the checkpoint (sigmoid noaux_tc, grouped,
// correction bias, routed_scaling_factor, fused shared slot); the method
// sets what its runner owns (apply_routed_scaling_factor_on_output,
// fused_shared_experts_scaling_factor). The model then builds TopK with
// output_format = experts->topk_output_format().
[[nodiscard]] std::unique_ptr<FusedMoE> make_glm_moe_dsa_experts(
    const GlmMoeDsaMoeSpec&, GlmMoeDsaExpertWeights, TopKConfig& routing,
    const PackageKernels&, const AutotuneTable*, const at::Device&);

}  // namespace qvac_grid
