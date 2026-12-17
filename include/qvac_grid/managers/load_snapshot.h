#pragma once

#include "qvac_grid/utils/json.h"
#include <chrono>
#include <filesystem>
#include <set>

namespace qvac_grid {
// One scheduler's live load, independent of metrics.
struct LoadSnapshot {
  double timestamp = 0;
  std::int64_t dp_rank = 0, num_running_reqs = 0, num_waiting_reqs = 0;
  std::int64_t num_waiting_uncached_tokens = 0, num_used_tokens = 0;
  std::int64_t num_total_tokens = 0, num_active_tokens = 0, num_prealloc_ready_tokens = 0;
  std::int64_t max_total_num_tokens = 0, max_running_requests = 0;
  double token_usage = 0, gen_throughput = 0, cache_hit_rate = 0, utilization = 0;
  std::int64_t total_prefill_uncached_tokens = 0, total_prefill_busy_us = 0;
  json::Value decode_moments, memory, speculative, lora, disaggregation, queues;
  // Rank-local metadata for the frontend and the scheduler metrics collector.
  std::string accelerator;
  // Actual capture buckets after clamping to the resolved request pool.
  json::Value decode_cuda_graph_bs;
  json::Value prefill_cuda_graph_bs;
  std::int64_t kv_available_tokens = 0, kv_evictable_tokens = 0;
  std::int64_t mamba_available_tokens = 0, mamba_evictable_tokens = 0, mamba_used_tokens = 0;
  json::Value scheduler_metrics{json::Value::Object{}};
  json::Value scheduler_counters{json::Value::Object{}};
  json::Value scheduler_histograms{json::Value::Object{}};
  // Per-priority queue counts are scheduler metadata, not part of /v1/loads.
  json::Value running_by_priority, waiting_by_priority;
  [[nodiscard]] json::Value to_dict(const std::set<std::string>& include = {}) const;
};

// Native counterpart of ShmLoadSnapshotWriter/Reader. The small JSON record
// uses the existing engine IPC directory and flock; no Python or metric flag.
class ShmLoadSnapshotWriter {
public:
  explicit ShmLoadSnapshotWriter(const std::filesystem::path& path);
  ~ShmLoadSnapshotWriter();
  ShmLoadSnapshotWriter(const ShmLoadSnapshotWriter&) = delete;
  void write(const LoadSnapshot& snapshot);
private:
  int fd_ = -1;
};
[[nodiscard]] LoadSnapshot read_load_snapshot(const std::filesystem::path& path);
} // namespace qvac_grid
