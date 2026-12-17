#include "qvac_grid/mem_cache/host_pool_group.h"
#include <atomic>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>

using namespace qvac_grid;
using I = std::int64_t;
void check(bool b) { if (!b) throw std::runtime_error("host pool check failed"); }
template<class F> void rejects(F f) {
  bool rejected = false;
  try { f(); } catch (const std::exception&) { rejected = true; }
  check(rejected);
}
HostIndices indices(std::initializer_list<I> x) { return std::make_shared<const std::vector<I>>(x); }

class CleanupPool : public HostKVCache {
 public:
  CleanupPool() : HostKVCache(4, 1) {}
  I free(HostIndices x) override {
    ++attempts;
    auto n = HostKVCache::free(std::move(x));
    if (fail) throw std::runtime_error("cleanup failure");
    return n;
  }
  int attempts = 0;
  bool fail = false;
};

class DomainPool : public HostKVCache {
 public:
  explicit DomainPool(std::shared_ptr<SharedPageEnvelopeHostBacking> d)
      : HostKVCache(4, 1), domain(std::move(d)) {}
  std::shared_ptr<SharedPageEnvelopeHostBacking> shared_allocation_domain() const override { return domain; }
  std::shared_ptr<SharedPageEnvelopeHostBacking> domain;
};

int main() {
  try {
    rejects([] { HostKVCache p(0, 1); });
    rejects([] { HostKVCache p(8, 3); });
    rejects([] { HostKVCache p(std::numeric_limits<I>::max(), 1, 2); });
    auto pool = std::make_shared<HostKVCache>(8, 2, 2);
    check(pool->logical_size() == 16 && pool->logical_page_size() == 4);
    rejects([&] { pool->alloc(-4); });
    rejects([&] { pool->alloc(2); });
    auto a = pool->alloc(8), b = pool->alloc(8);
    check(a && b && !pool->alloc(4));
    rejects([&] { pool->free(indices({0, 0})); });
    rejects([&] { pool->free(indices({-1})); });
    rejects([&] { pool->free(indices({16})); });
    check(pool->available_size() == 0);
    pool->free(a);
    rejects([&] { pool->free(a); });
    pool->free(b);
    check(*pool->alloc(16) == std::vector<I>({0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}));
    pool->clear();
    check(pool->alloc(0) && pool->available_size() == 16);

    // Logical anchors have no payload and no DCP widening, and permit an
    // empty capacity. Rejected partial frees leave the deferred FIFO intact.
    LogicalHostPool empty(0, 4);
    check(empty.alloc(0) && !empty.alloc(4) && empty.available_size() == 0);
    rejects([] { LogicalHostPool p(7, 4); });
    LogicalHostPool logical(16, 4, "page_first_direct");
    check(logical.logical_size() == 16 && logical.logical_page_size() == 4);
    check(logical.layout() == "page_first_direct" && !logical.shared_allocation_domain());
    check(logical.get_size_per_token() == 0 && logical.get_ksize_per_token() == 0);
    auto first = logical.alloc(8), second = logical.alloc(8);
    rejects([&] { logical.free(indices({0})); });
    check(logical.available_size() == 0);
    logical.free(second); logical.free(first);
    check(*logical.alloc(16) == std::vector<I>({8,9,10,11,12,13,14,15,0,1,2,3,4,5,6,7}));
    logical.clear();
    check(logical.available_size() == 16);

    auto p1 = std::make_shared<CleanupPool>(), p2 = std::make_shared<CleanupPool>();
    auto full = std::make_shared<HostKVCache>(4, 1);
    HostPoolGroup g({{"full", full, true, {}}, {"a", p1, false, {}}, {"b", p2, false, {}}});
    rejects([] { HostPoolGroup g({}); });
    rejects([&] { HostPoolGroup x({{"a", full, true, {}}, {"a", p1, false, {}}}); });
    rejects([&] { HostPoolGroup x({{"a", full, true, {}}, {"b", p1, true, {}}}); });
    rejects([&] { g.add_entry({"a", full, false, {}}); });
    rejects([&] { g.add_entry({"c", full, true, {}}); });
    auto held = full->alloc(4);
    int reclaim = 0;
    auto retry = g.alloc(4, {}, [&](I n) { check(n == 4); ++reclaim; full->free(held); });
    check(reclaim == 1 && retry);
    full->free(retry);
    g.add_entry({"z", std::make_shared<HostKVCache>(1, 1), false,
                 [](I) { throw std::runtime_error("reclaim failure"); }});
    p2->fail = true;
    std::vector<PoolTransfer> failed{{"a", {}, indices({1}), {}}, {"b", {}, indices({2}), {}},
                                    {"z", {}, indices({1,2}), {}}};
    bool original = false;
    try { g.resolve_host_transfers(failed); }
    catch (const std::runtime_error& e) { original = std::string(e.what()) == "reclaim failure"; }
    check(original && p1->attempts == 1 && p2->attempts == 1);
    check(!failed[0].host_indices && !failed[1].host_indices);
    check(p1->available_size() == 4 && p2->available_size() == 4);
    p2->fail = false;
    std::vector<PoolTransfer> ts{{"a", {}, indices({4,5}), {}}, {"a-side", {}, {}, "a"},
                                 {"primary-side", {}, {}, "full"}};
    auto primary = full->alloc(2), device = indices({6,7});
    check(g.resolve_host_transfers(ts, device, primary));
    check(ts[1].host_indices == ts[0].host_indices && ts[1].device_indices == ts[0].device_indices);
    check(ts[2].host_indices == primary && ts[2].device_indices == device);
    check(g.release_transfers(ts) == 2);
    full->free(primary);
    // Multiple fragments concatenate in source order; a lone fragment aliases.
    std::vector<PoolTransfer> spans{{"a", indices({3}), indices({9}), {}},
                                   {"a", indices({1}), indices({7}), {}}};
    auto merged = merge_source_transfers(spans, "a");
    check(merged && *merged->host_indices == std::vector<I>({3,1}));
    spans[1].host_indices.reset();
    check(!merge_source_transfers(spans, "a")->host_indices);

    // One domain exposed by two pools has one group lease; nested leases work.
    auto bytes = std::make_shared<std::vector<std::byte>>(64);
    std::vector<HostPageEnvelope> geometry{{"full", 1, 8}};
    auto domain = std::make_shared<SharedPageEnvelopeHostBacking>(bytes, std::span(*bytes), geometry);
    HostPoolGroup leases({{"a", std::make_shared<DomainPool>(domain), false, {}},
                          {"b", std::make_shared<DomainPool>(domain), false, {}}});
    { auto first = leases.layout_lease(); auto second = leases.layout_lease(); }
    domain->destroy_if_unused();

    // Concurrent alloc/free must not duplicate a live slot or lose capacity.
    HostKVCache concurrent(32, 1);
    std::atomic<bool> failed_thread = false;
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t) workers.emplace_back([&] {
      try { for (int i = 0; i < 1000; ++i) { auto x = concurrent.alloc(1); check(bool(x)); concurrent.free(x); } }
      catch (...) { failed_thread = true; }
    });
    for (auto& worker : workers) worker.join();
    check(!failed_thread && concurrent.available_size() == 32);
    std::cout << "host pool/group smoke passed\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
