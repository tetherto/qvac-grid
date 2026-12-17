#include "qvac_grid/mem_cache/kv_demand.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

#include <iostream>
#include <limits>
#include <string_view>

namespace {
using namespace qvac_grid;
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
template <class Error = std::invalid_argument, class F> void rejects(F&& call) {
  try { call(); } catch (const Error&) { return; }
  throw std::runtime_error("invalid demand accepted");
}

void smoke() {
  const std::vector<std::string> names{"target_window", "draft_window"};
  const auto same = KVDemand::same_tokens(names, 17, 3);
  require(same.checked(names).state_slots == 3, "state demand lost");
  rejects([&] { same.checked(std::vector<std::string>{"target_window"}); });
  rejects([&] { (void)KVDemand{.window_tokens = {{"unknown", 1}}}.completed(names); });
  rejects([&] { (void)KVDemand{.state_slots = -1}.completed(names); });
  rejects([&] { (void)KVDemand{.window_tokens = {{"target_window", -1}}}.completed(names); });
  require(KVDemand{}.completed(names).is_empty(), "missing eviction windows are zero");
  require(smallest_admissible_chunk(7, 8) == 0 &&
          smallest_admissible_chunk(100, 8, 12) == 24 &&
          !smallest_admissible_chunk({}, 8), "chunk alignment");
  require(largest_fitting_chunk([](auto n) { return n <= 67; }, 100, 24) == 48,
          "largest fitting aligned chunk");
  require(largest_fitting_chunk([](auto) { return true; },
              std::numeric_limits<std::int64_t>::max(), 1) ==
              std::numeric_limits<std::int64_t>::max(), "search overflow");
  try {
    (void)request_demand({.input_tokens = std::numeric_limits<std::int64_t>::max(),
                         .page_size = 16});
    throw std::runtime_error("overflow accepted");
  } catch (const std::overflow_error&) {}

  // FULL + MAMBA: already-free capacity is not requested a second time;
  // a FULL leaf cascade satisfies the state demand without another victim.
  std::int64_t full = 2, states = 0;
  UnifiedRadixCache::AllocatorPort port;
  port.available_size = [&] { return full; };
  port.mamba_available_size = [&] { return states; };
  port.free_kv = [&](const auto& ids) { full += ids.size(); };
  port.free_mamba = [&](auto) { ++states; };
  CacheInitParams params;
  params.tree_components = {unified_cache::ComponentType::FULL,
                           unified_cache::ComponentType::MAMBA};
  params.mamba_cache_chunk_size = 1;
  UnifiedRadixCache cache(port, params);
  const auto first = cache.insert({1, 2}, {1, 2}, 1, 0).last_node;
  cache.insert({3, 4}, {3, 4}, 2, 0);
  require(cache.evict_for_alloc(KVDemand{.full_tokens = 2}).num_tokens_evicted == 0,
          "demand already fits");
  auto freed = cache.evict_for_alloc(KVDemand{.full_tokens = 4, .state_slots = 1});
  require(freed.num_tokens_evicted == 2 && freed.mamba_num_evicted == 1 &&
          !cache.contains(first) && cache.total_size() == 2, "cascade over-evicted");
  const auto hit = cache.match_prefix({3, 4});
  auto lock = cache.lock(hit.last_node);
  require(cache.evict_for_alloc(KVDemand{.full_tokens = 100, .state_slots = 5})
              .num_tokens_evicted == 0, "locked state evicted");
  cache.unlock(lock);
  cache.evict_for_alloc(KVDemand{.state_slots = 2});
  require(cache.total_size() == 0 && states == 2, "state demand not reclaimed");

  // FULL + SWA: demand names the window and owner independently.
  SWATokenToKVPoolAllocator alloc(16, 8, 1, false);
  require(alloc.owner_available_size() == 16 && alloc.available_size() == 8,
          "owner capacity confused with joint capacity");
  rejects([&] { (void)alloc.window_available_size("unknown"); });
  params.tree_components = {unified_cache::ComponentType::FULL,
                           unified_cache::ComponentType::SWA};
  params.sliding_window_size = 2;
  UnifiedRadixCache window_cache(UnifiedRadixCache::swa_allocator_port(alloc), params);
  auto ids = alloc.alloc(4).value();
  InsertParams insert;
  const std::vector<std::int64_t> key{1, 2, 3, 4};
  const std::vector<std::int32_t> slots(ids.begin(), ids.end());
  insert.key = key; insert.value = slots;
  window_cache.insert(insert);
  // A window the tree keeps no slot for: window_slot_of throws.
  rejects<std::out_of_range>(
      [&] { window_cache.evict_for_alloc(KVDemand{.window_tokens = {{"draft", 1}}}); });
  freed = window_cache.evict_for_alloc(KVDemand{.full_tokens = 12,
                                               .window_tokens = {{"swa", 8}}});
  require(freed.swa_num_tokens_evicted == 4 && alloc.swa_available_size() == 8,
          "window demand not reclaimed");
  require(window_cache.reset(), "cache flush after eviction");
  alloc.clear();
  require(alloc.alloc(8).has_value(), "freed slots not reusable");
}

void checkpoint_policy() {
  for (const bool extra : {false, true}) {
    for (const int level : {2, 3}) {
      HybridPrefixCacheConfig config;
      config.kv_slots = 16; config.mamba_slots = extra ? 3 : 1;
      config.checkpoint_grid = 2; config.track_interval = 2;
      config.enable_mamba_extra_buffer = extra;
      config.hybrid_cache_checkpoints_level = level;
      HybridPrefixCache cache(config, {[](auto, auto) {}, [](auto) {}});
      HybridCacheRequest req;
      const std::vector<std::int64_t> key{1, 2, 3, 4, 5, 6};
      cache.match(req, key, 0);
      cache.admit(req);
      (void)cache.prepare_extend({{&req, 0, 4}});
      req.branching_seqlen = 4;
      const auto working = req.mamba;
      const auto tracking = req.ping_pong;
      require(cache.available_mamba() == 0, "pressure fixture has spare state");
      cache.cache_unfinished(req, key);
      require(cache.tree()->total_size() == 0 && req.mamba == working &&
                  req.ping_pong == tracking && !req.last_track_seqlen &&
                  !req.prev_track_seqlen,
              "failed checkpoint changed ownership or retained stale history");
      (void)cache.prepare_extend({{&req, 4, 2}});
      cache.release(req, key, true);
      require(cache.tree()->total_size() == 6 && cache.tree()->total_mamba_size() == 1,
              "finish could not donate after state pressure");
      require(cache.reset() && cache.available_mamba() == config.mamba_slots &&
                  cache.available_kv() == config.kv_slots,
              "state pressure leaked resources");
    }
  }
  // The cap is soft: preserve forks, locks and the tail; retire only state
  // at shallow interior nodes, retaining their token payload and counters.
  for (const bool locked : {false, true}) {
    std::vector<std::int32_t> freed;
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [](const auto&) { throw std::runtime_error("cap freed FULL KV"); };
    port.free_mamba = [&](auto slot) { freed.push_back(slot); };
    CacheInitParams params;
    params.tree_components = {unified_cache::ComponentType::FULL,
                             unified_cache::ComponentType::MAMBA};
    params.mamba_cache_chunk_size = 1;
    params.mamba_max_states_per_path = 1;
    UnifiedRadixCache cache(port, params);
    const auto first = cache.insert({1, 2}, {1, 2}, 1, 0).last_node;
    auto lock = locked ? std::optional{cache.lock(first)} : std::nullopt;
    const auto second = cache.insert({1, 2, 3, 4}, {1, 2, 3, 4}, 2, 2).last_node;
    require(cache.node_view(first).mamba_value.has_value() == locked,
            "path cap did not respect lock");
    require(cache.node_view(second).mamba_value == 2 && cache.total_size() == 4,
            "path cap changed tail/FULL");
    cache.unlock(lock);
    // first becomes a fork, so it remains even with cap 1.
    cache.insert({1, 2, 5, 6}, {1, 2, 5, 6}, 3, 2);
    require(cache.node_view(first).mamba_value.has_value() == locked,
            "fork state lost");
    require(cache.total_size() == 6 && cache.total_mamba_size() == (locked ? 3 : 2),
            "path cap accounting");
    require(freed == (locked ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{1}),
            "path cap freed slots more than once");
  }
  for (const bool extra : {false, true}) {
    for (const int level : {2, 3}) {
      HybridPrefixCacheConfig config;
      config.kv_slots = 64; config.mamba_slots = 8;
      config.checkpoint_grid = 2; config.track_interval = 2;
      config.enable_mamba_extra_buffer = extra;
      config.hybrid_cache_checkpoints_level = level;
      HybridPrefixCache cache(config, {[](auto, auto) {}, [](auto) {}});
      HybridCacheRequest req;
      const std::vector<std::int64_t> key{1, 2, 3, 4, 5, 6};
      cache.match(req, key, 0);
      cache.admit(req);
      (void)cache.prepare_extend({{&req, 0, 4}});
      const auto tracked = req.last_track_seqlen;
      cache.cache_unfinished(req, key);
      require(cache.tree()->total_size() == (level == 2 ? 0 : 4),
              "checkpoint level did not defer ordinary chunk");
      if (level == 2) {
        require(req.last_track_seqlen == tracked, "deferred checkpoint lost tracking history");
        req.branching_seqlen = 4;
        cache.cache_unfinished(req, key);
        require(cache.tree()->total_size() == 4, "fork checkpoint deferred");
      }
      (void)cache.prepare_extend({{&req, 4, 2}});
      cache.cache_unfinished(req, key);
      require(cache.tree()->total_size() == (level == 2 ? 4 : 6),
              "continued checkpoint policy");
      cache.release(req, key, true);
      require(cache.tree()->total_size() == 6, "finish lost the deferred checkpoint");
      require(cache.available_mamba() + cache.tree()->total_mamba_size() == 8,
              "checkpoint donation leaked a slot");
      require(cache.reset() && cache.available_mamba() == 8 && cache.available_kv() == 64,
              "checkpoint reset leaked resources");
    }
  }
}

void checkpoint_replay() {
  int extra, level, buffers, finished, keep;
  std::int64_t end, key_length, branch, latest, previous;
  while (std::cin >> extra >> level >> buffers >> finished >> end >> key_length
                  >> branch >> latest >> previous >> keep) {
    HybridPrefixCacheConfig config;
    config.kv_slots = 64; config.mamba_slots = 16;
    config.checkpoint_grid = 2; config.track_interval = 2;
    config.enable_mamba_extra_buffer = extra;
    config.mamba_track_slots = buffers;
    config.hybrid_cache_checkpoints_level = level;
    HybridPrefixCache cache(config, {[](auto, auto) {}, [](auto) {}});
    HybridCacheRequest req;
    std::vector<std::int64_t> key(static_cast<std::size_t>(end));
    std::iota(key.begin(), key.end(), 1);
    cache.match(req, key, 0);
    cache.admit(req);
    (void)cache.prepare_extend({{&req, 0, end}});
    req.branching_seqlen = branch < 0 ? std::nullopt : std::optional{branch};
    req.last_track_seqlen = latest < 0 ? std::nullopt : std::optional{latest};
    req.prev_track_seqlen = previous < 0 ? std::nullopt : std::optional{previous};
    req.last_track = keep;
    key.resize(static_cast<std::size_t>(key_length));
    if (!finished) cache.cache_unfinished(req, key);
    cache.release(req, key, finished);
    std::cout << cache.tree()->total_size() << ' ' << cache.tree()->total_mamba_size()
              << ' ' << cache.available_mamba() << ' ' << cache.available_kv();
    require(cache.reset() && cache.available_mamba() == 16 && cache.available_kv() == 64,
            "target checkpoint replay leaked resources");
    std::cout << '\n';
  }
}

void replay() {
  // Compact stdin protocol keeps generated cases out of the source tree.
  RequestDemandInputs x;
  std::int64_t chunk, w0, w1, hit0, hit1, align, limit, bound;
  while (std::cin >> x.input_tokens >> x.max_new_tokens >> x.page_size
      >> x.prefill_retire_lag >> x.eviction_interval >> x.checkpoint_interval
      >> x.decode_retire_lag >> chunk >> x.state_slots >> x.request_rows
      >> x.extra_tokens >> x.cached_tokens >> w0 >> w1 >> hit0 >> hit1
      >> align >> limit >> bound) {
    x.chunk_size = chunk < 0 ? std::nullopt : std::optional{chunk};
    x.windows = {{"target", w0 < 0 ? std::nullopt : std::optional{w0}},
                 {"draft", w1 < 0 ? std::nullopt : std::optional{w1}}};
    x.host_hit_lengths = {{"target", hit0}, {"draft", hit1}};
    const auto d = request_demand(x);
    const auto granule = chunk_granule(x.page_size, align);
    const auto smallest = smallest_admissible_chunk(x.chunk_size, x.page_size, align);
    const auto largest = largest_fitting_chunk([&](auto n) {
      auto trial = x;
      trial.input_tokens = n;
      trial.chunk_size = n;
      return request_demand(trial).window_tokens.at("target") <= bound;
    }, limit, granule);
    std::cout << d.full_tokens << ' ' << d.window_tokens.at("target") << ' '
              << d.window_tokens.at("draft") << ' ' << d.state_slots << ' '
              << d.request_rows << ' ' << granule << ' ' << smallest.value_or(-1)
              << ' ' << largest << '\n';
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--replay") replay();
    else if (argc == 2 && std::string_view(argv[1]) == "--checkpoint-replay") checkpoint_replay();
    else { smoke(); checkpoint_policy(); std::cout << "KV demand, reclaim and checkpoint policy pass\n"; }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
