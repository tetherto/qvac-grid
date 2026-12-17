#pragma once

#include "qvac_grid/mem_cache/host_memory_budget.h"
#include <memory>
#include <vector>

namespace qvac_grid {

// Routed device views expose host_capacity_bytes (or KV bytes). A wrapper
// contributes its leaves only. Recurrent storage is accounted beside
// the KV views; draft sidecars scale to the corresponding target view's
// capacity.
struct HiCachePoolByteView {
  std::int64_t host_capacity_bytes = 0;
  std::vector<HiCachePoolByteView> views;
};
struct HiCacheDraftByteView {
  HiCachePoolByteView pool;
  std::int64_t target_capacity = 0;
  std::int64_t draft_capacity = 0;
};
std::int64_t estimate_hicache_bytes(
    const HiCachePoolByteView& kv, std::int64_t recurrent_bytes,
    std::span<const HiCacheDraftByteView> drafts = {});

// Auto-sizing scope for the HiCache host pools. The assembly scope outlives all
// pool constructors. The ratio override persists; the budget is restored on
// exit. world_min is bound to one CPU-world MIN before any pool constructor
// runs. Fraction is null for an explicitly resolved size/ratio.
class AutoSizeHiCache {
 public:
  AutoSizeHiCache(bool enabled, std::optional<double> fraction, double& ratio,
      const std::function<std::int64_t()>& estimate, HostPagePolicy policy,
      const HostMemorySampler& sample,
      const std::function<double(double)>& world_min = {});
  AutoSizeHiCache(const AutoSizeHiCache&) = delete;
  AutoSizeHiCache& operator=(const AutoSizeHiCache&) = delete;
 private:
  std::unique_ptr<HostMemoryBudgetScope> budget_;
};

}  // namespace qvac_grid
