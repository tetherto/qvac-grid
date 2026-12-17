#include "qvac_grid/mem_cache/hybrid_pool_assembler.h"
#include "qvac_grid/mem_cache/hicache_auto_size.h"
#include <ATen/Parallel.h>
#include <iostream>
#include <limits>
#include <sstream>

using namespace qvac_grid;
using I = std::int64_t;
void check(bool value) { if (!value) throw std::runtime_error("Host construction check failed"); }
template<class F> void rejects(F&& f) {
  try { f(); } catch (const std::exception&) { return; }
  throw std::runtime_error("Host construction accepted invalid input");
}
struct CaptureAllocationLog {
  std::ostringstream text;
  std::streambuf* previous = std::cerr.rdbuf(text.rdbuf());
  ~CaptureAllocationLog() { std::cerr.rdbuf(previous); }
};
int main() {
  try {
    at::set_num_threads(1);
    int samples = 0, allocations = 0, freed = 0;
    HostPoolConstruction c;
    c.sizing.device_capacity = 4;
    c.sizing.host_to_device_ratio = 1;
    c.sample = [&](bool automatic) {
      check(!automatic); ++samples;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + 128, 0, 1};
    };
    c.allocate = [&](at::IntArrayRef dims, at::ScalarType type, auto) {
      ++allocations;
      I n = c10::elementSize(type);
      for (auto d : dims) n *= d;
      auto* data = new std::uint8_t[n];
      return at::from_blob(data, dims, [&](void* p) {
        ++freed; delete[] static_cast<std::uint8_t*>(p);
      }, at::TensorOptions().dtype(type));
    };
    // Actual tensors retain the mapping owner after pool destruction.
    auto pool = build_mha_host_pool(c, 2, {1, 1, 4, at::kHalf}, "page_first");
    check(pool->logical_size() == 6 && samples == 1 && allocations == 1);
    auto alias = pool->kv_buffer();
    pool.reset(); check(freed == 0);
    alias.reset(); check(freed == 1);
    {
      HostMemoryBudgetScope scope(128);
      auto first = build_mha_host_pool(c, 2, {1, 1, 4, at::kHalf}, "page_first");
      check(HostMemoryBudgetScope::current()->plain == 32);
      {
        CaptureAllocationLog log;
        rejects([&] { build_mha_host_pool(c, 2, {1, 1, 4, at::kHalf}, "page_first"); });
        check(log.text.str().empty());  // Rejected preflight reports no allocation.
      }
      check(samples == 1 && allocations == 2 && HostMemoryBudgetScope::current()->plain == 32);
      {
        HostMemoryBudgetScope nested(256);
        auto second = build_mha_host_pool(c, 2, {1, 1, 4, at::kHalf}, "page_first", 4);
        check(second->logical_size() == 4 && HostMemoryBudgetScope::current()->plain == 192);
      }
      check(HostMemoryBudgetScope::current()->plain == 32);
    }
    check(!HostMemoryBudgetScope::current() && freed == allocations);
    // Mapping arithmetic rejects before allocating or sampling host RAM.
    rejects([&] { build_mha_host_pool(c, 1, {1, 1, 4, at::kHalf}, "page_first",
                                    std::numeric_limits<I>::max()); });
    rejects([&] { resolve_host_pool_capacity({4, std::numeric_limits<double>::infinity(), 0, {}}, 1, 1); });
    rejects([&] { resolve_host_pool_capacity({std::numeric_limits<I>::max(), 1, 0, {}}, 1, 1); });
    rejects([&] { resolve_host_pool_capacity(c.sizing, 16, 2, 3); });
    check(samples == 1 && allocations == 3);
    // Failure midway through a recurrent pool releases already-built mappings;
    // the construction budget stays booked until the enclosing scope exits.
    MambaStateBufferInfo info{at::empty({2, 4, 6}), {at::empty({2, 4, 3})}, {at::empty({4, 2})}};
    const auto saved_allocate = c.allocate;
    c.allocate = [&](at::IntArrayRef dims, at::ScalarType type, std::optional<I> granularity) {
      if (allocations == 4) throw std::runtime_error("allocation failure");
      return saved_allocate(dims, type, granularity);
    };
    {
      HostMemoryBudgetScope scope(1000);
      rejects([&] { build_mamba_host_pool(c, info, "page_first"); });
      check(allocations == 4 && freed == 4 && HostMemoryBudgetScope::current()->plain == 600);
    }
    check(!HostMemoryBudgetScope::current());
    // One automatic scope covers both typed pools, including recurrent side
    // state. Constructors must book against it instead of resampling memory.
    c.allocate = saved_allocate;
    c.sizing.host_to_device_ratio = 2;
    int automatic_samples = 0, collective_calls = 0;
    c.sample = [&](bool automatic) {
      check(automatic); ++automatic_samples;
      return HostMemorySnapshot{kHiCacheHostMemoryReserveBytes + 1000, 0, 1};
    };
    {
      AutoSizeHiCache scope(true, 1., c.sizing.host_to_device_ratio,
          [] { return estimate_hicache_bytes({64, {}}, 320); }, {}, c.sample,
          [&](double value) { ++collective_calls; return value; });
      CaptureAllocationLog log;
      auto kv = build_mha_host_pool(c, 2, {1, 1, 4, at::kHalf}, "page_first");
      auto state = build_mamba_host_pool(c, info, "page_first");
      check(kv->logical_size() == 10 && state->logical_size() == 9);
      check(log.text.str() ==
          "Allocating hierarchical KV host pool: 10 tokens, 0.00 GB host memory.\n"
          "Allocating 0.00 GB host memory for hierarchical Mamba cache (9 state slots, layout=page_first).\n");
      check(HostMemoryBudgetScope::current()->plain == 120);
      check(automatic_samples == 1 && collective_calls == 1);
    }
    check(!HostMemoryBudgetScope::current() && allocations == freed);
    // Derived index capacity is not independently rounded or PP-synchronized.
    // Charge its extra physical padding pages in the same root budget.
    c.sizing = {4, 2., 0., [&](I) -> I { throw std::runtime_error("unexpected PP MIN"); }};
    {
      HostMemoryBudgetScope scope(1024);
      auto kv = build_mla_host_pool(c, 4, {2, 8, at::kHalf}, "page_first_direct", {}, 2);
      check(kv->logical_size() == 20 && kv->logical_page_size() == 4);
      const auto pages = kv->logical_size() / kv->logical_page_size();
      auto index = build_index_host_pool(c, pages, 2, {2, 16}, "page_first_direct", 2);
      check(index->logical_size() == kv->logical_size());
      check(index->get_mapping_lengths() == std::vector<I>{192});
      check(HostMemoryBudgetScope::current()->plain == 512);
      auto view = index->index_k_with_scale_buffer();
      const int before = freed;
      index.reset(); check(freed == before);
      view.reset(); check(freed == before + 1);
      auto unit = build_index_host_pool(c, 3, 1, {2, 8}, "layer_first");
      check(unit->logical_size() == 3 && unit->get_mapping_lengths() == std::vector<I>{80});
      check(HostMemoryBudgetScope::current()->plain == 432);
      const int allocated = allocations;
      rejects([&] { build_index_host_pool(c, 100, 2, {2, 16}, "layer_first"); });
      check(allocations == allocated && HostMemoryBudgetScope::current()->plain == 432);
      rejects([&] { build_mla_host_pool(c, 3, {2, 8, at::kHalf}, "layer_first", {}, 2); });
      rejects([&] { build_index_host_pool(c, std::numeric_limits<I>::max(), 2,
                                        {2, 16}, "layer_first"); });
      check(allocations == allocated);
    }
    check(!HostMemoryBudgetScope::current() && allocations == freed);
    std::cout << "host construction ownership/budget/overflow checks passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
