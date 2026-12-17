#pragma once

#include <map>
#include <string>

namespace qvac_grid {
using GraphMemoryUsage = std::map<std::string, double>;

// Keep zero-valued phases even when their capture family is disabled.
inline GraphMemoryUsage empty_graph_memory_usage() {
  return {{"prefill", 0.}, {"decode", 0.}, {"target_verify", 0.},
          {"draft_prefill", 0.}, {"draft_decode", 0.}, {"draft_extend", 0.}};
}
inline GraphMemoryUsage merge_graph_memory_usage(
    const GraphMemoryUsage& target, const GraphMemoryUsage& draft = {}) {
  auto result = empty_graph_memory_usage();
  for (const auto* usage : {&target, &draft})
    for (const auto& [phase, value] : *usage) result[phase] += value;
  return result;
}
} // namespace qvac_grid
