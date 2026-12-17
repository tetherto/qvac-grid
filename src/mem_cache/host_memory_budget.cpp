#include "qvac_grid/mem_cache/host_memory_budget.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
using I = std::int64_t;
thread_local std::optional<HostMemoryBudget> budget_context;

I add(I a, I b) {
  if ((b > 0 && a > std::numeric_limits<I>::max() - b) ||
      (b < 0 && a < std::numeric_limits<I>::min() - b))
    throw std::overflow_error("HiCache host memory byte count overflow");
  return a + b;
}
I floor_div(I value, I divisor) {
  return value / divisor - (value % divisor < 0);
}
void validate(HostPagePolicy policy) {
  if (policy.page_size < 0 ||
      (policy.mode != HugepageMode::Off && policy.page_size == 0))
    throw std::invalid_argument("HiCache hugepage policy requires a positive page size");
}
}  // namespace

HostMemoryBudget host_memory_budget_plain_hugetlb(
    const HostMemorySnapshot& snapshot, HostPagePolicy policy) {
  validate(policy);
  if (snapshot.ranks_per_host <= 0 || snapshot.available_bytes < 0 ||
      snapshot.free_hugetlb_bytes < 0)
    throw std::invalid_argument("HiCache requires valid host availability and local rank count");
  return {floor_div(snapshot.available_bytes - kHiCacheHostMemoryReserveBytes,
                    snapshot.ranks_per_host),
          policy.mode == HugepageMode::Off ? 0 :
              snapshot.free_hugetlb_bytes / snapshot.ranks_per_host};
}

I host_memory_budget_from_plain_hugetlb(HostMemoryBudget budget, HostPagePolicy policy) {
  validate(policy);
  if (policy.mode == HugepageMode::Prefer) {
    if (budget.hugetlb == 0) return budget.plain;
    return std::max(budget.plain, floor_div(budget.hugetlb, policy.page_size) * policy.page_size);
  }
  if (policy.mode == HugepageMode::Required)
    return floor_div(budget.hugetlb, policy.page_size) * policy.page_size;
  return budget.plain;
}

HostMemoryBudget host_memory_allocation_bytes(
    std::span<const I> lengths, I hugetlb_bookable_bytes, HostPagePolicy policy) {
  validate(policy);
  I plain = 0, rounded = 0;
  for (I length : lengths) {
    if (length < 0) throw std::invalid_argument("HiCache mapping length must be nonnegative");
    plain = add(plain, length);
    if (policy.mode != HugepageMode::Off) {
      const I remainder = length % policy.page_size;
      rounded = add(rounded, add(length, remainder ? policy.page_size - remainder : 0));
    }
  }
  if (policy.mode == HugepageMode::Off) return {plain, 0};
  if (policy.mode == HugepageMode::Required || rounded <= hugetlb_bookable_bytes)
    return {0, rounded};
  return {plain, 0};
}

HostMemoryBudgetScope::HostMemoryBudgetScope(HostMemoryBudget budget)
    : previous_(budget_context) {
  budget_context = budget;
}
HostMemoryBudgetScope::HostMemoryBudgetScope(I plain_bytes)
    : HostMemoryBudgetScope(HostMemoryBudget{plain_bytes, 0}) {}
HostMemoryBudgetScope::~HostMemoryBudgetScope() { budget_context = previous_; }
std::optional<HostMemoryBudget> HostMemoryBudgetScope::current() { return budget_context; }

HostMemoryPreflight host_memory_preflight(
    std::span<const I> lengths, HostPagePolicy policy, const HostMemorySampler& sample,
    bool auto_size, bool book) {
  validate(policy);
  const bool scoped = budget_context.has_value();
  if (!scoped && !sample) throw std::invalid_argument("HiCache host-memory sampler is missing");
  const HostMemoryBudget available = scoped ? *budget_context :
      host_memory_budget_plain_hugetlb(sample(auto_size), policy);
  const auto part = host_memory_allocation_bytes(lengths, available.hugetlb, policy);
  const I total = add(part.plain, part.hugetlb);
  const bool fits = part.plain <= available.plain && part.hugetlb <= available.hugetlb;
  const bool plain_fallback = policy.mode == HugepageMode::Prefer &&
                             part.plain > 0 && part.hugetlb == 0;
  if ((scoped || policy.mode == HugepageMode::Prefer) && !fits)
    return {total, std::min(add(available.plain, part.hugetlb),
                           add(part.plain, available.hugetlb))};
  if (scoped && book)
    budget_context = HostMemoryBudget{available.plain - part.plain,
        (plain_fallback ? 0 : available.hugetlb) - part.hugetlb};
  const I free = plain_fallback ? (available.hugetlb > 0 ?
      std::max(available.plain, available.hugetlb) : available.plain) :
      host_memory_budget_from_plain_hugetlb(available, policy);
  return {total, free};
}
}  // namespace qvac_grid
