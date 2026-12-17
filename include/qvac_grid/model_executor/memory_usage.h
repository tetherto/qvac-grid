#pragma once
#include "qvac_grid/model_executor/graph_memory_usage.h"

namespace qvac_grid {
// Startup measurements supplied by migrated ModelRunners. An unmigrated
// worker leaves its optional measurement absent.
struct ModelMemoryUsage {
  double weight_memory_usage_gb = 0., kv_cache_memory_usage_gb = 0.;
  double startup_available_gpu_memory_gb = 0.;
  GraphMemoryUsage graph_memory_usage, draft_graph_memory_usage;
};
} // namespace qvac_grid
