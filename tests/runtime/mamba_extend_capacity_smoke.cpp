// A matched request owns its COW slot before admission; a continued chunk
// owns its track pair too. Neither may evict unrelated cached checkpoints
// to reserve slots it already holds.
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include <iostream>
#include <vector>

int main() {
  int failures = 0;
  for (const auto page : {1, 4, 64}) {
    qvac_grid::HybridPrefixCacheConfig config;
    config.page_size = page;
    config.kv_slots = 512;
    config.mamba_slots = 5;
    qvac_grid::HybridPrefixCache cache(config, {{[](int, int) {}}, {[](int) {}}});
    for (int token : {1, 2}) {
      std::vector<std::int64_t> key(64, token);
      qvac_grid::HybridCacheRequest req;
      cache.match(req, key, 63);
      cache.admit(req);
      (void)cache.prepare_extend({{&req, 0, 64}});
      cache.release(req, key, true);
    }
    std::vector<std::int64_t> key(66, 1);
    qvac_grid::HybridCacheRequest req;
    const auto prefix = cache.match(req, key, 64);
    cache.admit(req);
    (void)cache.prepare_extend({{&req, prefix, 1}});
    const bool kept_on_admit = cache.evictable_mamba() == 1 && cache.available_mamba() == 0;
    (void)cache.prepare_extend({{&req, prefix + 1, 1}});
    const bool kept_on_continue = cache.evictable_mamba() == 1 && cache.available_mamba() == 0;
    cache.release(req, key, false);
    qvac_grid::HybridCacheRequest other;
    std::vector<std::int64_t> other_key(65, 2);
    const auto retained_hit = cache.match(other, other_key, 64);
    cache.not_admitted(other);
    if (!kept_on_admit || !kept_on_continue || retained_hit != 64) ++failures;
    std::cout << "page=" << page << " retained_checkpoint=" << retained_hit
              << " kept_on_admit=" << kept_on_admit << " kept_on_continue=" << kept_on_continue << '\n';
  }
  return failures ? 1 : 0;
}
