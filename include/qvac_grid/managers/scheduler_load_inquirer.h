#pragma once
#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/scheduler/scheduler.h"

namespace qvac_grid {
// A scheduler's load inquiry, without disaggregation or LoRA (neither is
// supported).
struct SchedulerLoadInquirer {
  const Scheduler& scheduler;
  LoadSnapshot snapshot;
  std::size_t grammar_queue_size = 0;
  bool waiting_queue_prefix_matched = false;
  double recent_cache_hit_rate = -1.;
  [[nodiscard]] LoadSnapshot get_loads() const;
};
} // namespace qvac_grid
