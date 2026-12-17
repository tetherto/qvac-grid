#include "qvac_grid/mem_cache/hicache_auto_size.h"
#include <limits>
#include <stdexcept>
#include <iostream>

using namespace qvac_grid;
static void check(bool b) { if (!b) throw std::runtime_error("HiCache auto-size smoke failed"); }
int main() {
  try {
    HostMemoryBudgetScope outer(HostMemoryBudget{17, 31});
    double ratio = 2;
    int estimates = 0, samples = 0, reductions = 0;
    auto estimate = [&] { ++estimates; return 1000; };
    auto sample = [&](bool automatic) {
      check(automatic); ++samples;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + 1000, 0, 1};
    };
    auto reduce = [&](double value) { ++reductions; check(value == .475); return .25; };
    {
      AutoSizeHiCache off(false, .5, ratio, estimate, {}, sample, reduce);
      AutoSizeHiCache explicit_size(true, {}, ratio, estimate, {}, sample, reduce);
      check(estimates == 0 && samples == 0 && reductions == 0 && ratio == 2);
    }
    struct ConstructionFailure {};
    try {
      AutoSizeHiCache scope(true, .5, ratio, estimate, {}, sample, reduce);
      check(ratio == .25 && estimates == 1 && samples == 1 && reductions == 1);
      check(*HostMemoryBudgetScope::current() == HostMemoryBudget{500, 0});
      const std::int64_t mappings[] = {300, 100};
      check(host_memory_preflight(mappings, {}).allocation_bytes == 400);
      check(*HostMemoryBudgetScope::current() == HostMemoryBudget{100, 0});
      throw ConstructionFailure{};
    } catch (const ConstructionFailure&) {}
    check(ratio == .25 && *HostMemoryBudgetScope::current() == HostMemoryBudget{17, 31});
    const HiCachePoolByteView kv{999, {{100, {}}, {200, {}}}};
    const HiCacheDraftByteView drafts[] = {{{10, {}}, 100, 3}, {{20, {}}, 10, 2}};
    check(estimate_hicache_bytes(kv, 50, drafts) == 783);
    bool overflow = false;
    try { estimate_hicache_bytes({std::numeric_limits<std::int64_t>::max(), {}}, 1); }
    catch (const std::invalid_argument&) { overflow = true; }
    check(overflow);
    // Discovery failures precede the collective and preserve the outer scope.
    bool failed = false;
    try {
      AutoSizeHiCache scope(true, .5, ratio, estimate, {}, [](bool) -> HostMemorySnapshot {
        throw std::runtime_error("cgroup unavailable");
      }, reduce);
    } catch (const std::runtime_error&) { failed = true; }
    check(failed && reductions == 1 && ratio == .25);
    check(*HostMemoryBudgetScope::current() == HostMemoryBudget{17, 31});
    std::cout << "HiCache auto-size lifetime/collective/overflow smoke passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
