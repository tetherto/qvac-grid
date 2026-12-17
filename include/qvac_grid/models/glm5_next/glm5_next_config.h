#pragma once

#include "qvac_grid/utils/json.h"
#include <filesystem>
#include <string_view>
#include <vector>

namespace qvac_grid {

// The GLM5-Next model config. Retain the resolved attributes, including
// optional/unknown HF fields. Geometry is read from this object by the model,
// never from a package-specific constant.
class Glm5NextConfig {
 public:
  // The vision rotary cache's declared extent before ModelRunner reserves it.
  static constexpr std::int64_t vision_rope_initial_positions = 8192;
  static Glm5NextConfig from_json(std::string_view contents);
  static Glm5NextConfig from_model_directory(const std::filesystem::path& path);
  const json::Value& text_config() const noexcept { return text_; }
  const json::Value& vision_config() const noexcept { return vision_; }
  const json::Value& quantization_config() const noexcept { return quantization_; }
  std::int64_t integer(std::string_view name) const { return text_.object().at(std::string(name)).integer(); }
  bool is_kda_layer(std::int64_t layer) const;
  bool is_sparse_layer(std::int64_t layer) const;
  std::vector<std::int64_t> linear_layer_ids() const;
  std::vector<std::int64_t> full_attention_layer_ids() const;
  void validate() const;
  void validate_tensor_parallel_size(std::int64_t tp_size) const;

 private:
  json::Value text_, vision_, quantization_;
};

}  // namespace qvac_grid
