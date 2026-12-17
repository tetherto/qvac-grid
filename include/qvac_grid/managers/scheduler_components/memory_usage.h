#pragma once

#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/model_executor/memory_usage.h"
#include <charconv>
#include <stdexcept>

namespace qvac_grid {
inline void update_memory_load(LoadSnapshot& load, const ModelMemoryUsage& usage) {
  // Python round(x, 3) rounds the binary input to the nearest decimal,
  // ties to even (std::round(x * 1000) has different tie behavior).
  const auto rounded = [](double value) {
    char buffer[128];
    const auto end = std::to_chars(buffer, buffer + sizeof(buffer), value,
                                   std::chars_format::fixed, 3);
    double result = 0.;
    if (end.ec != std::errc{} ||
        std::from_chars(buffer, end.ptr, result).ec != std::errc{})
      throw std::runtime_error("cannot round memory usage");
    return result;
  };
  double graph_gb = 0.;
  for (const auto& [_, value] : usage.graph_memory_usage) graph_gb += value;
  load.memory = json::Value(json::Value::Object{
      {"weight_gb", json::Value(rounded(usage.weight_memory_usage_gb))},
      {"kv_cache_gb", json::Value(rounded(usage.kv_cache_memory_usage_gb))},
      {"graph_gb", json::Value(rounded(graph_gb))},
      {"token_capacity", json::Value(load.max_total_num_tokens)}});
  auto metrics = load.scheduler_metrics.object();
  metrics["weight_memory_usage_gb"] = json::Value(usage.weight_memory_usage_gb);
  metrics["kv_cache_memory_usage_gb"] = json::Value(usage.kv_cache_memory_usage_gb);
  metrics["startup_available_gpu_memory_gb"] = json::Value(usage.startup_available_gpu_memory_gb);
  json::Value::Object phases;
  for (const auto& [phase, value] : merge_graph_memory_usage(
      usage.graph_memory_usage, usage.draft_graph_memory_usage)) phases.emplace(phase, json::Value(value));
  metrics["graph_memory_usage_gb"] = json::Value(std::move(phases));
  load.scheduler_metrics = json::Value(std::move(metrics));
}
} // namespace qvac_grid
