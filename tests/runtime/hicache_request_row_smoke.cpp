#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "hicache_test_controller.h"
#include <iostream>
#include <numeric>
using namespace qvac_grid;
using namespace hicache_test;
int main() {
  for (int page : {1, 4}) for (bool fail : {false, true}) {
    HybridPrefixCacheConfig config;
    config.page_size = page;
    config.kv_slots = 128;
    HybridPrefixCache cache(config, {});
    auto owner = std::make_unique<Controller>();
    auto* controller = owner.get();
    owner->group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
        {"kv", std::make_shared<HostKVCache>(128, page), true, {}}});
    // The fixture takes real slots from the existing request allocator. It
    // hands their ownership to the cache's load commit, with no copy emulation.
    owner->allocate_full = [&](I count) {
      HybridCacheRequest reservation;
      (void)cache.prepare_extend({{&reservation, 0, count}});
      return ids(reservation.kv);
    };
    cache.tree()->init_hicache(std::move(owner), "write_through");
    std::vector<I> key(33); std::iota(key.begin(), key.end(), 100);
    for (int repeat = 0; repeat < 16; ++repeat) {
      HybridCacheRequest seed;
      cache.match(seed, key, 0);
      cache.admit(seed);
      (void)cache.prepare_extend({{&seed, 0, 32}});
      cache.release(seed, std::vector<I>(key.begin(), key.begin() + 32), true);
      cache.tree()->match_prefix(std::vector<I>(key.begin(), key.begin() + 16));
      cache.tree()->writing_check(true);
      check(cache.tree()->evict(EvictParams{.num_tokens=16}).num_tokens_evicted == 16,
            "fixture must demote only the leaf");
      HybridCacheRequest req;
      check(cache.match(req, key, 32) == 16 && req.host_hit_length == 16,
            "request must retain the resident ancestor and host promise");
      const auto original = *req.last_node;
      const auto receipt = cache.tree()->lock(original);
      controller->fail_load = fail;
      auto count = cache.init_load_back(req);
      check(count && *count == (fail ? 0 : 16), "request row load outcome");
      check(req.kv == cache.tree()->path_device_indices(*req.last_node),
            "restored row must be the tree's exact FULL path");
      check(req.kv_committed_len == (fail ? 16 : 32) &&
            req.cache_protected_len == req.kv_committed_len &&
            req.cached_tokens == req.kv_committed_len, "restored ownership boundary");
      check((*req.last_node != original) == !fail, "load changes only successful anchor");
      cache.admit(req);
      cache.tree()->unlock(receipt);  // original anchor, not req.last_node
      if (!fail) {
        check(cache.tree()->transfers_in_flight(), "pending load must retain its receipt");
        cache.tree()->ready_to_load_host_cache();
        cache.tree()->loading_check(1);
      }
      const auto prefix = static_cast<I>(req.kv.size());
      (void)cache.prepare_extend({{&req, prefix, 33 - prefix}});
      cache.release(req, key, false);  // cancellation releases only request KV
      cache.tree()->evict(EvictParams{.num_tokens=128});
      cache.tree()->evict_host(128);
      check(cache.available_kv() == 128, "cancel/evict/reuse leaked or double-freed KV");
      check(cache.reset(), "completed row must leave no lock or transfer receipt");
    }
  }
  std::cout << "HiCache request rows: 64 load/decline/cancel/reuse cycles passed\n";
}
