#pragma once

// Host memory construction helpers for host pools. Availability/cgroup
// discovery and allocator policy are supplied by callers; this module owns only
// per-rank accounting, not memory or reservations.
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace qvac_grid {

enum class HugepageMode { Off, Prefer, Required };
struct HostPagePolicy {
  std::int64_t page_size = 0;
  HugepageMode mode = HugepageMode::Off;
};
struct HostMemoryBudget {
  std::int64_t plain = 0;
  std::int64_t hugetlb = 0;
  bool operator==(const HostMemoryBudget&) const = default;
};
struct HostMemorySnapshot {
  std::int64_t available_bytes;
  std::int64_t free_hugetlb_bytes;
  std::int64_t ranks_per_host;
};
struct HostMemoryPreflight {
  std::int64_t allocation_bytes;
  std::int64_t available_bytes;
  bool operator==(const HostMemoryPreflight&) const = default;
};

// 10 GiB OS/other-process reserve, applied before the local-rank split.
inline constexpr std::int64_t kHiCacheHostMemoryReserveBytes = 10LL * (1LL << 30);
using HostMemorySampler = std::function<HostMemorySnapshot(bool auto_size)>;

HostMemoryBudget host_memory_budget_plain_hugetlb(
    const HostMemorySnapshot& snapshot, HostPagePolicy policy);
std::int64_t host_memory_budget_from_plain_hugetlb(
    HostMemoryBudget budget, HostPagePolicy policy);
HostMemoryBudget host_memory_allocation_bytes(
    std::span<const std::int64_t> mapping_lengths,
    std::int64_t hugetlb_bookable_bytes, HostPagePolicy policy);

// Stack-local and non-movable: construction/destruction occurs on the same
// thread. Nested scopes restore the enclosing snapshot even after exceptions.
class HostMemoryBudgetScope {
 public:
  explicit HostMemoryBudgetScope(HostMemoryBudget budget);
  explicit HostMemoryBudgetScope(std::int64_t plain_bytes);
  ~HostMemoryBudgetScope();
  HostMemoryBudgetScope(const HostMemoryBudgetScope&) = delete;
  HostMemoryBudgetScope& operator=(const HostMemoryBudgetScope&) = delete;
  static std::optional<HostMemoryBudget> current();
 private:
  std::optional<HostMemoryBudget> previous_;
};

// No sampler is called in a scope. Outside one it is called exactly once;
// auto_size is forwarded so platform discovery fails, rather than falling back
// to MemAvailable, when it cannot read the cgroup headroom. Failed admissions
// and book=false leave a scope unchanged.
HostMemoryPreflight host_memory_preflight(
    std::span<const std::int64_t> mapping_lengths, HostPagePolicy policy,
    const HostMemorySampler& sample = {}, bool auto_size = false, bool book = true);

}  // namespace qvac_grid
