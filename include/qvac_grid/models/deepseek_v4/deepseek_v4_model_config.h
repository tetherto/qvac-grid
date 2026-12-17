#pragma once

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// Configuration needed to construct and shard DeepSeek V4 without importing
// Transformers. Values are read directly from the checkpoint config.json.
struct DeepseekV4ModelConfig {
  std::vector<std::string> architectures;
  std::string model_type;
  std::string torch_dtype;
  std::string hidden_act;
  std::string expert_dtype;
  std::string quant_method;
  std::string quant_format;
  std::string quant_scale_format;
  std::string scoring_func;
  std::string topk_method;
  std::string moe_runner_backend;  // Runtime choice; auto follows the FP4 override.
  std::int64_t vocab_size{};
  // config.json eos_token_id (TpModelWorker::Info::eos_token_ids).
  std::vector<std::int64_t> eos_token_ids;
  std::int64_t hidden_size{};
  std::int64_t num_hidden_layers{};
  std::int64_t max_position_embeddings{};
  std::int64_t num_attention_heads{};
  std::int64_t num_key_value_heads{};
  std::int64_t head_dim{};
  std::int64_t q_lora_rank{};
  std::int64_t o_lora_rank{};
  std::int64_t qk_rope_head_dim{};
  std::int64_t o_groups{};
  std::int64_t index_n_heads{};
  std::int64_t index_head_dim{};
  std::int64_t index_topk{};
  std::int64_t n_routed_experts{};
  std::int64_t n_shared_experts{};
  std::int64_t num_experts_per_tok{};
  std::int64_t n_group{};
  std::int64_t topk_group{};
  std::int64_t moe_intermediate_size{};
  std::int64_t num_hash_layers{};
  std::int64_t sliding_window{};
  std::int64_t hc_mult{};
  std::int64_t hc_sinkhorn_iters{};
  std::int64_t num_nextn_predict_layers{};
  std::int64_t dspark_block_size{};
  std::int64_t dspark_noise_token_id{};
  std::int64_t dspark_markov_rank{};
  // Config "sample_from_anchor" (default True).  The draft query block is
  // gamma when true and gamma + 1 (anchor row dropped) when false; the draft
  // implements both forms (dspark_draft_query_tokens).
  bool dspark_sample_from_anchor{true};
  // Config "dspark_markov_head_type" first, then "markov_head_type".
  // DSparkV4MarkovHead implements only the "vanilla" head.
  std::string dspark_markov_head_type{"vanilla"};
  std::vector<std::int64_t> dspark_target_layer_ids;
  std::vector<std::int64_t> compress_ratios;
  std::vector<std::int64_t> weight_block_size;
  double rms_norm_eps{};
  double hc_eps{};
  double rope_theta{};
  double compress_rope_theta{};
  // config.json "rope_scaling" (YaRN), applied to compressed layers only.
  std::string rope_scaling_type;
  json::Value rope_scaling;
  double rope_scaling_factor{1.0};
  double rope_scaling_beta_fast{32.0};
  double rope_scaling_beta_slow{1.0};
  std::int64_t rope_scaling_original_max_position_embeddings{0};
  // DeepSeek V2/V4 config attributes that default when absent. They are
  // validated, not silently ignored: the values below are the only ones the
  // packaged kernels implement.
  std::int64_t first_k_dense_replace{0};
  std::int64_t moe_layer_freq{1};
  bool router_fp32{false};
  bool enable_lm_head_fp32{false};
  double routed_scaling_factor{};
  double swiglu_limit{};
  bool attention_bias{};
  bool tie_word_embeddings{};
  bool norm_topk_prob{};
  // unified_kv layout (a per-request SWA ring). Flash-0731 leaves it unset;
  // the CUDA pool rejects it.
  bool unified_kv{false};

  [[nodiscard]] static DeepseekV4ModelConfig
  from_json(std::string_view contents);
  [[nodiscard]] static DeepseekV4ModelConfig
  from_model_directory(const std::filesystem::path& model_directory);

  void validate() const;
  void validate_tensor_parallel(std::int64_t tensor_parallel_size) const;
  void validate_runtime_compatibility(std::int64_t tensor_parallel_size,
                                      std::int64_t max_sequence_length,
                                      std::int64_t layer_limit = 0) const;
};

}  // namespace qvac_grid
