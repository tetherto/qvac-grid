#include "qvac_grid/mem_cache/hicache_auto_size.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
using I = std::int64_t;
I add(I a, I b) {
  if (a < 0 || b < 0 || a > std::numeric_limits<I>::max() - b)
    throw std::invalid_argument("HiCache byte estimate overflows int64");
  return a + b;
}
I pool_bytes(const HiCachePoolByteView& pool) {
  I total = 0;
  if (pool.views.empty()) return add(0, pool.host_capacity_bytes);
  for (const auto& view : pool.views) total = add(total, pool_bytes(view));
  return total;
}
I fraction_bytes(I bytes, double fraction) {
  const double value = static_cast<double>(bytes) * fraction;
  if (!std::isfinite(value) || value < -std::ldexp(1.0, 63) || value >= std::ldexp(1.0, 63))
    throw std::invalid_argument("HiCache budget is outside int64 range");
  return static_cast<I>(value);
}
}  // namespace

I estimate_hicache_bytes(const HiCachePoolByteView& kv, I recurrent,
                        std::span<const HiCacheDraftByteView> drafts) {
  I total = add(pool_bytes(kv), recurrent);
  for (const auto& draft : drafts) {
    if (draft.target_capacity < 0 || draft.draft_capacity <= 0)
      throw std::invalid_argument("HiCache draft capacity must be positive");
    // Exact integer multiplication before division, without losing precision
    // when a small draft is mirrored into a much larger target.
    const auto scaled = static_cast<__int128>(pool_bytes(draft.pool)) * draft.target_capacity / draft.draft_capacity;
    if (scaled > std::numeric_limits<I>::max())
      throw std::invalid_argument("HiCache draft estimate overflows int64");
    total = add(total, static_cast<I>(scaled));
  }
  return total;
}

AutoSizeHiCache::AutoSizeHiCache(bool enabled, std::optional<double> fraction,
    double& ratio, const std::function<I()>& estimate, HostPagePolicy policy,
    const HostMemorySampler& sample, const std::function<double(double)>& world_min) {
  if (!enabled || !fraction) return;
  if (!std::isfinite(*fraction) || *fraction <= 0 || *fraction > 1)
    throw std::invalid_argument("--hicache-host-memory-fraction must be in (0, 1].");
  if (!estimate || !sample) throw std::invalid_argument("HiCache auto-sizing needs device bytes and host memory discovery");
  const I bytes = estimate();
  if (bytes <= 0) throw std::invalid_argument("HiCache auto-sizing requires positive device pool bytes");
  const auto snapshot = sample(true);
  const auto parts = host_memory_budget_plain_hugetlb(snapshot, policy);
  const I budget = fraction_bytes(host_memory_budget_from_plain_hugetlb(parts, policy), *fraction);
  // Reserve 5% for page rounding, allocator metadata and staging buffers.
  double resolved = std::min(ratio, static_cast<double>(budget) * (1.0 - 0.05) / static_cast<double>(bytes));
  if (world_min) resolved = world_min(resolved);
  if (!std::isfinite(resolved) || resolved <= 0)
    throw std::invalid_argument("No host memory is left for HiCache after the 10 GiB reserve; set --hicache-ratio or --hicache-size explicitly.");
  const auto requested = ratio;
  budget_ = std::make_unique<HostMemoryBudgetScope>(HostMemoryBudget{
      fraction_bytes(parts.plain, *fraction), fraction_bytes(parts.hugetlb, *fraction)});
  ratio = resolved;
  std::clog << "HiCache auto-sizing: ratio " << requested << " -> " << ratio
            << "; host bytes per rank " << budget << " (fraction " << *fraction
            << ", " << snapshot.ranks_per_host << " ranks on this host)\n";
}
}  // namespace qvac_grid
