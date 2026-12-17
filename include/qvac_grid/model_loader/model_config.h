#pragma once

#include "qvac_grid/utils/json.h"
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace qvac_grid {

// Architecture-neutral fields used before selecting a model adapter.
struct ModelConfig {
  std::string model_type;
  std::string text_model_type;
  std::vector<std::string> architectures;
  std::string quant_method;
  json::Value quantization_config;
  bool language_model_only = false;
  bool has_image_tokens = false;
  std::int64_t dspark_block_size = 0;
  // Context length from hf_text_config: the first of CONTEXT_LENGTH_KEYS
  // present, times the rope-scaling factor, else 2048.
  std::int64_t derived_context_length = 2048;

  [[nodiscard]] static ModelConfig from_json(std::string_view contents);
  [[nodiscard]] static ModelConfig from_model_directory(
      const std::filesystem::path& model_directory);
};

}  // namespace qvac_grid
