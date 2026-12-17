#pragma once

#include "qvac_grid/utils/json.h"
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {

// Text configuration of the Qwen3.5 family.
// Qwen3_5ForConditionalGeneration nests it under "text_config";
// Qwen3_5ForCausalLM stores it at the top level. Missing keys take the
// defaults below; every dimension the runtime uses comes from here.
struct Qwen3_5TextConfig {
  std::string architecture;
  std::int64_t vocab_size = 151936;
  std::int64_t hidden_size = 2048;
  std::int64_t intermediate_size = 5632;
  std::int64_t num_hidden_layers = 48;
  std::int64_t num_attention_heads = 16;
  std::int64_t num_key_value_heads = 2;
  std::int64_t head_dim = 256;
  std::string hidden_act = "silu";
  // None (swish) or "sigmoid": RMSNormGated activation of the GDN output.
  std::optional<std::string> output_gate_type;
  std::int64_t max_position_embeddings = 32768;
  std::optional<double> final_logit_softcapping;
  std::optional<double> logit_scale;
  double rms_norm_eps = 1e-6;
  bool tie_word_embeddings = false;
  bool attention_bias = false;
  // True when the config omits attn_output_gate.
  bool attn_output_gate = true;
  std::int64_t full_attention_interval = 0;
  // Rotary embedding (rope_parameters / rope_scaling).
  double rope_theta = 10000.0;
  json::Value rope_scaling;
  double partial_rotary_factor = 0.25;
  std::vector<std::int64_t> mrope_section;
  bool mrope_interleaved = false;
  bool is_mrope_enabled = false;
  // Gated DeltaNet.
  std::int64_t linear_conv_kernel_dim = 4;
  std::int64_t linear_key_head_dim = 128;
  std::int64_t linear_value_head_dim = 128;
  std::int64_t linear_num_key_heads = 16;
  std::int64_t linear_num_value_heads = 32;
  // Config value, else the model default (float32 for Qwen3.5), before the
  // --mamba-ssm-dtype override.
  std::string mamba_ssm_dtype = "float32";
  std::int64_t mtp_num_hidden_layers = 0;
  // Absent from Qwen3.5 configs (0); the MTP head is mtp_num_hidden_layers.
  std::int64_t num_nextn_predict_layers = 0;
  std::vector<std::int64_t> eos_token_ids;

  // Layer l is full attention iff (l + 1) % full_attention_interval == 0;
  // HF "layer_types" is not used.
  [[nodiscard]] bool is_full_attention_layer(std::int64_t layer) const;
  [[nodiscard]] std::vector<std::int64_t> full_attention_layer_ids() const;
  [[nodiscard]] std::vector<std::int64_t> linear_attention_layer_ids() const;
  [[nodiscard]] std::int64_t rotary_dim() const;
  // KV layers of the checkpoint's MTP draft, which the target's KV token
  // budget prices: the draft pool holds max_total_tokens rows of each.
  [[nodiscard]] std::int64_t eagle_draft_kv_layers() const { return mtp_num_hidden_layers; }
  // Semantic operation in the package, using the checkpoint's head size
  // and the model's resolved KV-cache dtype. Missing specializations are
  // rejected by PackageKernels, never substituted with another dtype.
  [[nodiscard]] std::string full_attention_module(bool fp8_kv_cache) const {
    return "batch_prefill_bf16_" + std::string(fp8_kv_cache ? "e4m3" : "bf16") +
           "_hd" + std::to_string(head_dim);
  }
  [[nodiscard]] std::int64_t linear_key_dim() const {
    return linear_key_head_dim * linear_num_key_heads;
  }
  [[nodiscard]] std::int64_t linear_value_dim() const {
    return linear_value_head_dim * linear_num_value_heads;
  }
  // q, k and v channels entering the causal Conv1D.
  [[nodiscard]] std::int64_t linear_conv_dim() const {
    return 2 * linear_key_dim() + linear_value_dim();
  }

  [[nodiscard]] static Qwen3_5TextConfig from_model_directory(
      const std::filesystem::path& model_directory);
  // Structural invariants the model code assumes.
  void validate() const;
  void validate_tensor_parallel_size(std::int64_t tp_size) const;
  [[nodiscard]] Qwen3_5TextConfig rank_config(std::int64_t tp_size) const;
};

}  // namespace qvac_grid
