#include <iostream>
#include <stdexcept>
#include <vector>
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
void run(std::int64_t page, bool enabled) {
  qvac_grid::HybridPrefixCacheConfig config;
  config.page_size = page;
  config.kv_slots = 16 * page;
  config.enable_radix = enabled;
  config.mamba_slots = 0;
  // A full-attention worker has no recurrent checkpoint or tracking grid.
  config.checkpoint_grid = 0;
  config.track_interval = 0;
  qvac_grid::HybridStateOps state;
  state.clear = [](auto) { throw std::runtime_error("FULL cleared recurrent state"); };
  state.copy = [](auto, auto) { throw std::runtime_error("FULL copied recurrent state"); };
  qvac_grid::HybridPrefixCache cache(config, state);
  std::vector<std::int64_t> key(3 * page + 1, 7);
  qvac_grid::HybridCacheRequest first;
  require(cache.match(first, key, 0) == 0, "cold match");
  cache.admit(first);
  (void)cache.prepare_extend({{&first, 0, 2 * page}});
  cache.cache_unfinished(first, key);
  require(first.cache_protected_len == (enabled ? 2 * page : 0), "unfinished checkpoint");
  require(!cache.tracks_checkpoints() && first.mamba == -1, "FULL must have no Mamba");
  (void)cache.prepare_extend({{&first, 2 * page, page + 1}});
  cache.release(first, key, true);
  const auto retained = (3 * page + 1) / page * page;
  require(cache.evictable_kv() == (enabled ? retained : 0), "finished checkpoint");
  require(cache.available_kv() == config.kv_slots - (enabled ? retained : 0), "tail free");
  qvac_grid::HybridCacheRequest second;
  auto hit = cache.match(second, key, 2 * page);
  require(hit == (enabled ? 2 * page : 0), "warm match");
  cache.admit(second);
  (void)cache.prepare_extend({{&second, hit, 3 * page + 1 - hit}});
  auto decode = cache.prepare_decode({&second});
  key.push_back(8);
  cache.release(second, key, true);
  require(cache.available_mamba() == 0, "FULL acquired recurrent slots");
  require(cache.reset(), "idle reset");
  require(cache.available_kv() == config.kv_slots, "reset leaked KV");
  qvac_grid::HybridCacheRequest aborted;
  (void)cache.match(aborted, key, 0);
  cache.admit(aborted);
  (void)cache.prepare_extend({{&aborted, 0, page + 1}});
  cache.release(aborted, key, false);
  require(cache.available_kv() == config.kv_slots, "abort leaked KV");

  // Two cold requests allocate independently, then publish the same prefix.
  // The second publication must return duplicate pages and adopt the first
  // request's locked pages without freeing either request's private tail.
  qvac_grid::HybridCacheRequest left, right;
  for (auto* request : {&left, &right}) {
    require(cache.match(*request, key, 2 * page) == 0, "expected cold sibling");
    cache.admit(*request);
  }
  (void)cache.prepare_extend({{&left, 0, 2 * page}, {&right, 0, 2 * page}});
  cache.cache_unfinished(left, key);
  cache.cache_unfinished(right, key);
  require((left.kv == right.kv) == enabled, "duplicate prefix adoption");
  if (enabled) require(!cache.reset(), "reset must reject live tree locks");
  (void)cache.prepare_decode({&left, &right});
  cache.release(left, key, false);
  cache.release(right, key, true);
  require(cache.reset(), "sibling locks leaked");
  require(cache.available_kv() == config.kv_slots, "duplicate prefix leaked KV");
}
}
int main() {
  try {
    for (auto page : {1, 4, 64}) for (bool enabled : {false, true}) run(page, enabled);
    qvac_grid::HybridPrefixCacheConfig invalid;
    invalid.kv_slots = 64;
    invalid.mamba_slots = 2;
    invalid.sliding_window_size = 4;
    invalid.swa_kv_slots = 32;
    bool rejected = false;
    try { qvac_grid::HybridPrefixCache cache(invalid, {}); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "FULL + SWA + MAMBA must be rejected");
    invalid.sliding_window_size.reset();
    invalid.mamba_slots = -1;
    rejected = false;
    try { qvac_grid::HybridPrefixCache cache(invalid, {}); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "negative Mamba capacity must not select FULL-only");
    std::cout << "pages=1,4,64 sharing=off,on status=pass\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
