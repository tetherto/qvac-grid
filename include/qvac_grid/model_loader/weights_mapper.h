#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

// Longer patterns match first; among equal lengths, vector order decides.
struct WeightsMapper {
  using Mapping = std::vector<std::pair<std::string, std::optional<std::string>>>;
  Mapping orig_to_new_substr;
  Mapping orig_to_new_prefix;
  Mapping orig_to_new_suffix;

  [[nodiscard]] std::optional<std::string> map_name(std::string key) const;
  [[nodiscard]] std::vector<std::string> apply_list(const std::vector<std::string>& values) const;
};

}  // namespace qvac_grid
