#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "qvac_grid/utils/json.h"

namespace qvac_grid {

// Shared checkpoint diagnostics, including ring admission's layer-type list.
std::string dflash_config_repr(const json::Value&);

// Indices refer to post-layer hidden states; the target model owns conversion
// to capture points.
[[nodiscard]] std::vector<std::int64_t> build_target_layer_ids(
    int num_target_layers, int num_draft_layers);

// Checkpoint-only value object for the DFLASH draft configuration. Explicit
// nulls on the four optional convolution/selector fields are retained.
struct DFlashDraftConfig {
  std::optional<std::int64_t> num_hidden_layers, num_target_layers, block_size;
  std::optional<std::int64_t> conv_kernel_size, conv_group_size;
  std::optional<std::int64_t> selector_rank, selector_top_k;
  double output_multiplier = 1.0;
  std::optional<double> final_logit_softcapping;
  std::optional<std::vector<std::int64_t>> target_layer_ids;
  std::string mask_token = "<|MASK|>";
  std::optional<std::int64_t> mask_token_id;
  // Non-Domino projector values are not checked; retain the JSON value.
  json::Value projector_type;
  std::optional<bool> shift_label;
  std::optional<std::int64_t> pure_draft_prefix_len, gru_hidden_dim, emb_dim;
  bool attention_sink_bias = false;
  std::optional<double> attention_value_scale;
  bool is_mla = false;

  [[nodiscard]] bool is_domino() const;
  [[nodiscard]] std::int64_t require_num_layers() const;
  [[nodiscard]] std::optional<std::int64_t> resolve_block_size(
      std::optional<std::int64_t> default_value = std::nullopt) const;
  [[nodiscard]] std::vector<std::int64_t> resolve_target_layer_ids(
      std::int64_t target_num_layers,
      std::optional<std::int64_t> draft_num_layers = std::nullopt) const;
};

[[nodiscard]] DFlashDraftConfig parse_dflash_draft_config(
    const json::Value& draft_hf_config);
void validate_dflash_mla_draft_config(const json::Value& draft_hf_config);

// Preserve entries here: the model's per-layer attention resolver validates
// their names. Layout eligibility for the checkpoint-local swa_window_size
// comes from the draft model's hook, keeping architecture identifiers out of
// the shared speculative engine.
[[nodiscard]] std::optional<json::Value::Array> get_dflash_layer_types(
    const json::Value& config);
[[nodiscard]] std::optional<std::int64_t> get_dflash_attention_sliding_window_size(
    const json::Value& config, bool uses_checkpoint_swa_window);

}  // namespace qvac_grid
