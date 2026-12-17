#pragma once

#include "qvac_grid/utils/json.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// GlmMoeDsaForCausalLM, read from the checkpoint's config.json. Every
// geometry value comes from the checkpoint; nothing here is a GLM-5.3
// constant. Construction rejects, by name, every configuration the model does
// not implement.
class GlmMoeDsaConfig {
 public:
  static GlmMoeDsaConfig from_json(std::string_view contents);
  static GlmMoeDsaConfig from_value(json::Value config);
  static GlmMoeDsaConfig from_model_directory(const std::filesystem::path& directory);

  [[nodiscard]] const json::Value& raw() const noexcept { return raw_; }
  [[nodiscard]] const json::Value& quantization_config() const noexcept { return quantization_; }

  // Geometry.
  std::int64_t hidden_size = 0, num_hidden_layers = 0, vocab_size = 0;
  std::int64_t num_attention_heads = 0, q_lora_rank = 0, kv_lora_rank = 0;
  std::int64_t qk_nope_head_dim = 0, qk_rope_head_dim = 0, v_head_dim = 0;
  std::int64_t intermediate_size = 0, moe_intermediate_size = 0;
  std::int64_t n_routed_experts = 0, n_shared_experts = 0, num_experts_per_tok = 0;
  std::int64_t n_group = 1, topk_group = 1;
  std::int64_t first_k_dense_replace = 0, moe_layer_freq = 1;
  std::int64_t max_position_embeddings = 0, num_nextn_predict_layers = 0;
  std::int64_t index_n_heads = 0, index_head_dim = 0, index_topk = 0;
  double rms_norm_eps = 1e-6, rope_theta = 10000, routed_scaling_factor = 1;
  bool norm_topk_prob = true;
  // NeoX-style RoPE is the negation of each: rope_interleave for the MLA,
  // indexer_rope_interleave for the indexer.
  bool rope_interleave = true, indexer_rope_interleave = false;
  bool index_share_for_mtp_iteration = false;
  std::vector<std::int64_t> eos_token_ids;
  // Block-FP8 checkpoint layout (Fp8Config): [block_n, block_k]. A ModelOpt
  // NVFP4 checkpoint has no block-FP8 tensor; its NEXTN experts are
  // requantized with [128, 128] blocks.
  std::array<std::int64_t, 2> weight_block_size{0, 0};
  // ModelOpt MIXED_PRECISION (nvidia/GLM-5.3-NVFP4): NVFP4 routed experts
  // (group 16), per-tensor FP8 dense MLP layers, everything else BF16.
  bool nvfp4_experts = false;

  [[nodiscard]] std::int64_t qk_head_dim() const noexcept { return qk_nope_head_dim + qk_rope_head_dim; }
  // DeepseekV2AttentionMLA.scaling (no rope_scaling: no mscale).
  [[nodiscard]] double softmax_scale() const;
  // DeepseekV2DecoderLayer._is_layer_sparse; the NEXTN layer is sparse.
  [[nodiscard]] bool is_sparse_layer(std::int64_t layer) const;
  // dsa_layer_skips_topk over this config: indexer_types, cli_factor,
  // index_topk_pattern, then index_topk_freq/offset.
  [[nodiscard]] bool skips_topk(std::int64_t layer) const;
  // Target layers that own an indexer (DeepseekV2AttentionMLA builds one
  // when not skip_topk); the NEXTN layer always owns one.
  [[nodiscard]] std::vector<std::int64_t> indexer_layer_ids() const;
  // Checkpoint layer index of the NEXTN block (num_hidden_layers).
  [[nodiscard]] std::int64_t nextn_layer_id() const noexcept { return num_hidden_layers; }

  // Topology checks for the rank-local shapes of every TP-sharded weight,
  // including block-scale alignment. Rejects with the failing dimension.
  void validate_tensor_parallel_size(std::int64_t tp_size) const;

 private:
  void validate() const;
  json::Value raw_, quantization_;
};

// The backends, KV dtype and quantization resolved for one rank's device.
// Values the user set explicitly are kept (and validated); empty or "auto" is
// resolved here.
struct GlmMoeDsaRuntimeConfig {
  std::int64_t context_length = 0;
  std::int64_t page_size = 64;
  std::string attention_backend = "dsa";
  std::string kv_cache_dtype;            // "fp8_e4m3" | "bfloat16"
  std::string dsa_prefill_backend, dsa_decode_backend;
  std::string moe_runner_backend;        // "flashinfer_trtllm" on SM10x
  std::string fp8_gemm_backend = "auto"; // DeepGEMM block FP8
  // Dense MHA prefill up to this KV length; index_topk by default.
  std::int64_t dense_prefill_kv_len_threshold = 0;
  // install_shared_experts_fusion_decision: GlmMoeDsaForCausalLM fuses its
  // single shared expert unless --disable-shared-experts-fusion; the NEXTN
  // class (GlmMoeDsaForCausalLMNextN) never does.
  std::int64_t num_fused_shared_experts = 0;
  std::int64_t draft_num_fused_shared_experts = 0;
  // EAGLE/NEXTN: verify width (steps + 1); 0 without speculation.
  std::int64_t speculative_width = 0;
  // _flashinfer_allreduce_fusion_auto_enable: GlmMoeDsaForCausalLM is in
  // _FLASHINFER_ALLREDUCE_FUSION_ARCHS (SM90/SM10x, TP > 1).
  bool flashinfer_allreduce_fusion = false;
  // flashinfer_comm_fusion._resolve_backend("auto"): mnnvl on SM10x, trtllm
  // on SM90 (--flashinfer-allreduce-fusion-backend has no flag here yet).
  bool flashinfer_allreduce_fusion_mnnvl = false;
};

struct RuntimeBackendArgs;
struct ModelRuntimeContext;
// Rejects backend flags the port does not implement for this architecture.
void validate_glm_moe_dsa_backend_args(const RuntimeBackendArgs&);
// CUDA-free part (both the coordinator and each rank call it).
[[nodiscard]] GlmMoeDsaRuntimeConfig resolve_glm_moe_dsa_runtime_config(
    const GlmMoeDsaConfig&, const ModelRuntimeContext&);
// Device part, at the rank's device boundary before weights are built.
void resolve_glm_moe_dsa_device_config(GlmMoeDsaRuntimeConfig&, const GlmMoeDsaConfig&,
    const RuntimeBackendArgs&, int device_major, int device_minor);

}  // namespace qvac_grid
