#include "qvac_grid/model_loader/weights_mapper.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {

std::optional<std::string> WeightsMapper::map_name(std::string key) const {
  const auto apply = [&](const Mapping& mapping, auto position, bool suffix = false) {
    std::vector<std::size_t> order(mapping.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
      return mapping[a].first.size() > mapping[b].first.size();
    });
    for (auto i : order) {
      const auto& [pattern, replacement] = mapping[i];
      const auto pos = position(pattern);
      if (pos == std::string::npos) continue;
      if (!replacement) return false;
      if (suffix && pattern.empty()) throw std::invalid_argument("empty weight mapper suffix");
      key.replace(pos, pattern.size(), *replacement);
      break;
    }
    return true;
  };
  if (!apply(orig_to_new_substr, [&](const auto& s) { return key.find(s); }) ||
      !apply(orig_to_new_prefix, [&](const auto& s) {
        return key.starts_with(s) ? std::size_t{0} : std::string::npos;
      }) ||
      !apply(orig_to_new_suffix, [&](const auto& s) {
        return key.ends_with(s) ? key.size() - s.size() : std::string::npos;
      }, true)) return std::nullopt;
  return key;
}

std::vector<std::string> WeightsMapper::apply_list(const std::vector<std::string>& values) const {
  std::vector<std::string> result;
  for (const auto& value : values)
    if (auto mapped = map_name(value)) result.push_back(std::move(*mapped));
  return result;
}

}  // namespace qvac_grid
