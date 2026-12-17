#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <unordered_set>

#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"

namespace qvac_grid {

// Parsed Hugging Face safetensors index for the bundled target and DSpark
// weights. This validates names and shard presence before GPU allocation.
class DeepseekV4WeightSchema final {
 public:
  [[nodiscard]] static DeepseekV4WeightSchema
  from_index_json(std::string_view contents);
  [[nodiscard]] static DeepseekV4WeightSchema
  from_model_directory(const std::filesystem::path& model_directory);

  void validate(const DeepseekV4ModelConfig& config,
                const std::filesystem::path& model_directory) const;

  // Checkpoint name adapters of the target and DeepSeek-V4 DSpark loaders. A
  // null DSpark result means the draft model skips the tensor.
  [[nodiscard]] static std::string remap_target_weight_name(
      std::string_view checkpoint_name);
  [[nodiscard]] static std::optional<std::string> remap_dspark_weight_name(
      std::string_view checkpoint_name, bool confidence_head_enabled = true);

  [[nodiscard]] std::size_t tensor_count() const noexcept {
    return tensor_names_.size();
  }
  [[nodiscard]] const std::set<std::string, std::less<>>& shard_files() const
      noexcept {
    return shard_files_;
  }
  [[nodiscard]] const std::map<std::string, std::string, std::less<>>&
  weight_map() const noexcept {
    return weight_map_;
  }

 private:
  std::unordered_set<std::string> tensor_names_;
  std::set<std::string, std::less<>> shard_files_;
  std::map<std::string, std::string, std::less<>> weight_map_;
};

}  // namespace qvac_grid
