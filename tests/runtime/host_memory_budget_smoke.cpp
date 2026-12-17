#include "qvac_grid/mem_cache/host_memory_budget.h"

#include <array>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace qvac_grid;
using I = std::int64_t;
void require(bool value) { if (!value) throw std::runtime_error("host budget check failed"); }
template<class F> void rejects(F&& f) {
  try { f(); } catch (const std::exception&) { return; }
  throw std::runtime_error("expected rejection");
}
int main() {
  try {
    const HostPagePolicy prefer{8, HugepageMode::Prefer}, required{8, HugepageMode::Required};
    const std::array<I, 2> lengths{9, 9};
    require(host_memory_allocation_bytes(lengths, 31, prefer) == HostMemoryBudget{18, 0});
    require(host_memory_allocation_bytes(lengths, 32, prefer) == HostMemoryBudget{0, 32});
    require(host_memory_allocation_bytes(lengths, 0, required) == HostMemoryBudget{0, 32});
    const auto split = host_memory_budget_plain_hugetlb({kHiCacheHostMemoryReserveBytes - 1, 23, 4}, prefer);
    require(split == HostMemoryBudget{-1, 5}); // Python floors negative headroom.
    require(!HostMemoryBudgetScope::current());
    {
      HostMemoryBudgetScope outer({100, 31});
      require(host_memory_preflight(lengths, prefer, {}, false, false) == HostMemoryPreflight{18, 100});
      require(HostMemoryBudgetScope::current() == HostMemoryBudget{100, 31});
      require(host_memory_preflight(lengths, prefer) == HostMemoryPreflight{18, 100});
      require(HostMemoryBudgetScope::current() == HostMemoryBudget{82, 0});
      try {
        HostMemoryBudgetScope inner({0, 32});
        require(host_memory_preflight(lengths, required) == HostMemoryPreflight{32, 32});
        require(HostMemoryBudgetScope::current() == HostMemoryBudget{0, 0});
        throw 42;
      } catch (int) {}
      require(HostMemoryBudgetScope::current() == HostMemoryBudget{82, 0});
      auto child = std::async(std::launch::async, [&] {
        require(!HostMemoryBudgetScope::current());
        HostMemoryBudgetScope scope({42, 32});
        require(host_memory_preflight(lengths, prefer) == HostMemoryPreflight{32, 42});
      });
      child.get();
      require(HostMemoryBudgetScope::current() == HostMemoryBudget{82, 0});
      require(host_memory_preflight(lengths, required) == HostMemoryPreflight{32, 0});
      require(HostMemoryBudgetScope::current() == HostMemoryBudget{82, 0});
      auto no_sampling = [](bool) -> HostMemorySnapshot { throw std::runtime_error("sample in scope"); };
      host_memory_preflight({}, {}, no_sampling, true);
    }
    require(!HostMemoryBudgetScope::current());
    int samples = 0;
    auto sampler = [&](bool auto_size) {
      require(auto_size); ++samples;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + 99, 64, 2};
    };
    require(host_memory_preflight(lengths, prefer, sampler, true) == HostMemoryPreflight{32, 49});
    require(samples == 1 && !HostMemoryBudgetScope::current());
    rejects([&] { host_memory_preflight({}, {}); });
    rejects([&] { host_memory_allocation_bytes(std::array<I, 1>{-1}, 0, {}); });
    rejects([&] { host_memory_allocation_bytes(std::array<I, 2>{std::numeric_limits<I>::max(), 1}, 0, {}); });
    rejects([&] { host_memory_allocation_bytes(std::array<I, 1>{std::numeric_limits<I>::max()}, 0, required); });
    rejects([&] { host_memory_budget_plain_hugetlb({0, 0, 0}, {}); });
    rejects([&] { host_memory_preflight({}, {0, HugepageMode::Required}, sampler); });
    std::cout << "PASS host budget nested/thread scopes, fallback, failed booking, sampling and overflow\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
