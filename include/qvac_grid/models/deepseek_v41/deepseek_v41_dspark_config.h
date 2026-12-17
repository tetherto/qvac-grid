#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"

namespace qvac_grid {
// DSpark draft configuration and its per-stage settings.
struct DeepseekV41DSparkConfig {
  std::int64_t gamma{}, noise_token{}, markov_rank{};
  bool sample_from_anchor{true};
  std::vector<std::int64_t> target_layers;
  static DeepseekV41DSparkConfig from_config(const json::Value& config);
  json::Value stage_config(const json::Value& config) const;
};
// Translate only checkpoint-local MTP tensors into the parameter graph's
// layer namespace. Target and vocabulary tensors are deliberately excluded.
std::string deepseek_v41_dspark_parameter_name(std::string_view name);
}  // namespace qvac_grid
