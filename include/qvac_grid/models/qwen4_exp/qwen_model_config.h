#pragma once

#include "qvac_grid/layers/attention/gated_delta_config.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// Rejects a TP size no layout can serve, before any checkpoint or package is
// read. Head divisibility (validate_runtime_compatibility) and package
// coverage (require_qwen_package_tensor_parallel_size) are checked later.
void require_qwen_tensor_parallel_size(std::int64_t tensor_parallel_size);
inline constexpr std::int64_t qwen_qsa_context_capacity = 131072;

// Routed-expert weight format packaged by this build. FP8 uses the [128,128]
// block-scaled CUTLASS/Triton path; NVFP4 uses the ModelOpt group-16 FP4
// experts through FlashInfer's CUTLASS fused MoE.
enum class QwenExpertQuantization {
  Fp8Block128,
  Nvfp4Group16,
};

[[nodiscard]] const char* to_string(QwenExpertQuantization quantization);

// The Qwen4Exp text config's architecture fields. Construction reads these
// values from config.json; validate_runtime_compatibility() separately
// describes the shapes for which this build currently packages AOT kernels.
struct QwenModelConfig {
  std::string model_type;
  std::string text_model_type;
  std::string dtype;
  std::string hidden_act;
  std::string output_gate_type;
  std::string quant_method;
  std::string mamba_ssm_dtype;
  bool attention_bias{};
  bool tie_word_embeddings{};
  bool norm_topk_prob{};
  bool mrope_interleaved{};

  std::int64_t vocab_size{};
  std::int64_t hidden_size{};
  std::int64_t num_hidden_layers{};
  std::int64_t max_position_embeddings{};
  std::int64_t eos_token_id{};
  std::vector<std::int64_t> eos_token_ids;

  std::int64_t hc_count{};
  std::int64_t hc_lowrank{};
  double rms_norm_eps{};

  std::int64_t num_attention_heads{};
  std::int64_t num_key_value_heads{};
  std::int64_t head_dim{};
  double partial_rotary_factor{};
  double rope_theta{};
  std::vector<std::int64_t> mrope_section;

  std::int64_t linear_conv_kernel_dim{};
  std::int64_t linear_key_head_dim{};
  std::int64_t linear_value_head_dim{};
  std::int64_t linear_num_key_heads{};
  std::int64_t linear_num_value_heads{};

  std::int64_t num_experts{};
  std::int64_t num_experts_per_tok{};
  std::int64_t moe_intermediate_size{};
  std::int64_t shared_expert_intermediate_size{};

  std::int64_t indexer_budget{};
  std::int64_t indexer_compress_ratio{};
  std::int64_t indexer_head_dim{};
  std::int64_t indexer_kv_heads{};
  std::int64_t indexer_n_heads{};

  std::int64_t ngram_size{};
  std::int64_t heads_per_ngram{};
  std::int64_t ple_embed_dim{};
  std::int64_t ple_conv_kernel_size{};
  std::int64_t ngram_vocab_size_base{};
  std::int64_t make_ngram_vocab_size_divisible_by{};
  std::int64_t split_ngram_parts{};
  std::vector<std::int64_t> ple_layer_ids;
  std::vector<std::string> layer_types;
  std::vector<std::int64_t> fp8_weight_block_size;
  QwenExpertQuantization expert_quantization{
      QwenExpertQuantization::Fp8Block128};
  std::int64_t nvfp4_group_size{};

  [[nodiscard]] static QwenModelConfig from_json(std::string_view contents);
  [[nodiscard]] static QwenModelConfig from_model_directory(
      const std::filesystem::path& model_directory);

  [[nodiscard]] bool layer_uses_qsa(std::int64_t zero_based_layer) const;
  [[nodiscard]] bool layer_has_ple(std::int64_t zero_based_layer) const;

  // Validate general relationships independent of a particular kernel build.
  void validate() const;

  [[nodiscard]] GatedDeltaConfig gated_delta_config() const;

  // Fail before loading weights when the parsed configuration does not match
  // the H100 AOT specializations shipped by this repository.
  void validate_runtime_compatibility(
      std::int64_t tensor_parallel_size,
      std::int64_t max_sequence_length,
      std::int64_t layer_limit = 0) const;
};

}  // namespace qvac_grid
