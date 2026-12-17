// CPU-only unit test for qvac_grid::UnifiedRadixCache with FULL + MAMBA
// components, page_size 1, LRU. Randomized parity with SGLang is covered by
// qvac_grid_unified_radix_cache_differential (through
// qvac_grid_unified_radix_cache_replay); these are hand-derived scenarios.

#include <cstdint>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/unified_cache/full_component.h"
#include "qvac_grid/mem_cache/unified_cache/mamba_component.h"
#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: " #cond \
                << '\n';                                                   \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

using qvac_grid::DecLockRefParams;
using qvac_grid::EvictParams;
using qvac_grid::KVDemand;
using qvac_grid::UnifiedRadixCache;

// The FULL + MAMBA tree of a hybrid linear-attention model.
qvac_grid::CacheInitParams full_mamba_params(std::int64_t page_size, std::int64_t grid) {
  qvac_grid::CacheInitParams params;
  params.page_size = page_size;
  params.tree_components = {qvac_grid::unified_cache::ComponentType::FULL,
                            qvac_grid::unified_cache::ComponentType::MAMBA};
  params.mamba_cache_chunk_size = grid;
  return params;
}
using Kv = std::vector<std::int32_t>;
using Event = std::variant<Kv, std::int32_t>;  // KV free or mamba free

// The allocators are a free log; their available sizes count the slots freed
// so far (kv_scale per KV slot), less the KV frees a free group still holds.
struct Harness {
  std::vector<Event> events;
  std::int64_t kv_freed = 0;
  std::int64_t kv_held = 0;  // freed inside the open free group
  bool free_group = false;
  std::int64_t kv_scale = 1;
  std::int64_t kv_reserve = 0;
  std::int64_t mamba_freed = 0;
  UnifiedRadixCache cache;
  explicit Harness(std::int64_t grid, std::int64_t page_size = 1)
      : cache(make_port(), full_mamba_params(page_size, grid)) {}
  UnifiedRadixCache::AllocatorPort make_port() {
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [this](const Kv& slots) {
      events.emplace_back(slots);
      kv_freed += static_cast<std::int64_t>(slots.size());
      if (free_group) kv_held += static_cast<std::int64_t>(slots.size());
    };
    port.free_mamba = [this](std::int32_t slot) {
      events.emplace_back(slot);
      ++mamba_freed;
    };
    port.available_size = [this] { return kv_available(); };
    port.mamba_available_size = [this] { return mamba_freed; };
    return port;
  }
  std::int64_t kv_available() const {
    return std::max<std::int64_t>(0, (kv_freed - kv_held) * kv_scale - kv_reserve);
  }
  // The demand of an allocation that needs `tokens` KV slots and `states`
  // mamba slots more than the allocators now hold.
  KVDemand demand_beyond_available(std::int64_t tokens, std::int64_t states) const {
    return KVDemand{.full_tokens = tokens > 0 ? kv_available() + tokens : 0,
                    .state_slots = states > 0 ? mamba_freed + states : 0};
  }
  void free_group_end() {
    free_group = false;
    kv_held = 0;
  }
  std::vector<Event> take() {
    auto out = std::move(events);
    events.clear();
    return out;
  }
};

EvictParams evict_params(std::int64_t num_tokens, std::int64_t mamba_num,
                         std::int64_t swa_num_tokens = 0) {
  EvictParams params;
  params.num_tokens = num_tokens;
  params.swa_num_tokens = swa_num_tokens;
  params.mamba_num = mamba_num;
  return params;
}

bool is_kv(const Event& e, const Kv& expected) {
  return std::holds_alternative<Kv>(e) && std::get<Kv>(e) == expected;
}
bool is_mamba(const Event& e, std::int32_t expected) {
  return std::holds_alternative<std::int32_t>(e) &&
         std::get<std::int32_t>(e) == expected;
}

void test_split_match_insert_duplicates() {
  Harness h(2);
  auto& c = h.cache;
  auto ins = c.insert({1, 2, 3, 4, 5, 6}, {10, 11, 12, 13, 14, 15}, 100, 0);
  CHECK(ins.prefix_len == 0 && !ins.mamba_exist);
  CHECK(c.full_evictable_size() == 6 && c.mamba_evictable_size() == 1);
  const auto leaf = ins.last_node;

  // Partial edge: splits [1..6] at 3; the prefix node has no mamba state so
  // the best node is root, and the branching point is on the grid (2).
  auto m = c.match_prefix({1, 2, 3, 9});
  CHECK(m.last_node == c.root_id());
  CHECK(m.device_indices.empty());
  CHECK(m.full_kv_hit_length == 3);
  CHECK(!m.mamba_value.has_value());
  CHECK(m.mamba_branching_seqlen == std::optional<std::int64_t>(2));
  CHECK(c.node_count() == 3);
  CHECK(c.node_view(leaf).key == (std::vector<std::int64_t>{4, 5, 6}));
  const auto mid = *c.node_view(leaf).parent;
  CHECK(c.node_view(mid).full_value == (Kv{10, 11, 12}));
  CHECK(!c.node_view(mid).mamba_value.has_value());

  // Inserting exactly the split prefix commits a mamba value onto it.
  ins = c.insert({1, 2, 3}, {10, 11, 12}, 101, 3);
  CHECK(ins.prefix_len == 3 && !ins.mamba_exist && ins.last_node == mid);
  CHECK(h.take().empty());
  CHECK(c.mamba_evictable_size() == 2);

  m = c.match_prefix({1, 2, 3, 4, 5, 6, 7});
  CHECK(m.last_node == leaf);
  CHECK(m.device_indices == (Kv{10, 11, 12, 13, 14, 15}));
  CHECK(m.full_kv_hit_length == 6);
  CHECK(m.mamba_value == std::optional<std::int32_t>(100));
  CHECK(!m.mamba_branching_seqlen.has_value());

  // Duplicate KV beyond prev_prefix_len is freed; existing mamba -> exist.
  ins = c.insert({1, 2, 3, 4, 5, 6}, {10, 11, 12, 20, 21, 22}, 102, 3);
  CHECK(ins.prefix_len == 6 && ins.mamba_exist && ins.last_node == leaf);
  auto ev = h.take();
  CHECK(ev.size() == 1 && is_kv(ev[0], {20, 21, 22}));

  // prev_prefix_len 0: every overlapped node frees its slice, in walk order.
  ins = c.insert({1, 2, 3, 4, 5, 6, 7}, {30, 31, 32, 33, 34, 35, 36}, 103, 0);
  CHECK(ins.prefix_len == 6 && !ins.mamba_exist);
  ev = h.take();
  CHECK(ev.size() == 2 && is_kv(ev[0], {30, 31, 32}) &&
        is_kv(ev[1], {33, 34, 35}));
  CHECK(c.total_size() == 7 && c.total_mamba_size() == 3);

  bool threw = false;
  try {
    c.insert({8}, {40}, std::nullopt, 0);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(c.total_size() == 7);
  ins = c.insert({}, {}, std::nullopt, 0);
  CHECK(ins.mamba_exist && ins.last_node == c.root_id());
}

void test_full_eviction_lru_order() {
  Harness h(64);
  auto& c = h.cache;
  c.insert({1, 1}, {10, 11}, 1, 0);
  c.insert({2, 2}, {20, 21}, 2, 0);
  c.insert({3, 3}, {30, 31}, 3, 0);
  c.match_prefix({1, 1});  // A becomes most recent
  auto r = c.evict(evict_params(3, 0));
  CHECK(r.num_tokens_evicted == 4 && r.mamba_num_evicted == 2 && r.swa_num_tokens_evicted == 0);
  auto ev = h.take();
  CHECK(ev.size() == 4 && is_kv(ev[0], {20, 21}) && is_mamba(ev[1], 2) &&
        is_kv(ev[2], {30, 31}) && is_mamba(ev[3], 3));
  CHECK(c.total_size() == 2 && c.full_evictable_size() == 2);

  // A leaf's parent becomes a leaf and is pushed back into the heap.
  Harness h2(64);
  auto& c2 = h2.cache;
  c2.insert({1, 2}, {10, 11}, 1, 0);
  c2.insert({1, 2, 3}, {10, 11, 12}, 2, 2);
  r = c2.evict_for_alloc(h2.demand_beyond_available(3, 0));
  CHECK(r.num_tokens_evicted == 3 && r.mamba_num_evicted == 2);
  ev = h2.take();
  CHECK(ev.size() == 4 && is_kv(ev[0], {12}) && is_mamba(ev[1], 2) &&
        is_kv(ev[2], {10, 11}) && is_mamba(ev[3], 1));
  CHECK(c2.total_size() == 0 && c2.node_count() == 1);
}

// Matching a prefix must not refresh its untouched suffix.
void test_partial_match_preserves_suffix_lru() {
  namespace uc = qvac_grid::unified_cache;
  for (const std::int64_t page : {1, 4, 64}) {
    Harness h(64, page);
    auto& c = h.cache;
    std::vector<std::int64_t> cold(2 * page, 1), hot(2 * page, 2);
    Kv cold_slots(2 * page), hot_slots(2 * page);
    for (std::int32_t i = 0; i < 2 * page; ++i) {
      cold_slots[i] = i + 1;
      hot_slots[i] = i + 1 + 2 * page;
    }
    const auto cold_node = c.insert(cold, cold_slots, 1, 0).last_node;
    const auto hot_node = c.insert(hot, hot_slots, 2, 0).last_node;
    cold.resize(page);
    c.match_prefix(cold);
    CHECK(c.lru_order(uc::ComponentType::MAMBA) ==
          (std::vector<qvac_grid::RadixNodeId>{hot_node, cold_node}));
    const auto evicted = c.evict(evict_params(0, 1));
    CHECK(evicted.mamba_num_evicted == 1);
    CHECK(!c.contains(cold_node));
    CHECK(c.contains(hot_node));
  }
}

void test_mamba_eviction_tombstone_then_leaf() {
  Harness h(64);
  auto& c = h.cache;
  c.insert({1, 2}, {10, 11}, 1, 0);
  const auto leaf = c.insert({1, 2, 3, 4}, {10, 11, 12, 13}, 2, 2).last_node;
  auto r = c.evict(evict_params(0, 1));  // LRU mamba is the internal node: tombstone only
  CHECK(r.num_tokens_evicted == 0 && r.mamba_num_evicted == 1);
  auto ev = h.take();
  CHECK(ev.size() == 1 && is_mamba(ev[0], 1));
  CHECK(c.total_size() == 4 && c.mamba_evictable_size() == 1);
  auto m = c.match_prefix({1, 2});
  CHECK(m.last_node == c.root_id() && m.full_kv_hit_length == 2);
  m = c.match_prefix({1, 2, 3, 4});
  CHECK(m.last_node == leaf && m.device_indices.size() == 4);

  r = c.evict_for_alloc(h.demand_beyond_available(0, 1));  // now a device leaf: whole node goes, KV first
  CHECK(r.num_tokens_evicted == 2 && r.mamba_num_evicted == 1);
  ev = h.take();
  CHECK(ev.size() == 2 && is_kv(ev[0], {12, 13}) && is_mamba(ev[1], 2));
  CHECK(c.total_size() == 2 && c.total_mamba_size() == 0);
}

void test_locks_and_reset() {
  Harness h(64);
  auto& c = h.cache;
  const auto node = c.insert({5, 6, 7}, {50, 51, 52}, 9, 0).last_node;
  const auto receipt = c.inc_lock_ref(node);
  CHECK(receipt.node_id == std::optional<qvac_grid::RadixNodeId>(node));
  CHECK(receipt.delta == std::optional<std::int64_t>(3));  // FULL tokens newly protected
  CHECK(!receipt.swa_uuid_for_lock.has_value() && receipt.skipped_lock_components.empty());
  CHECK(c.full_protected_size() == 3 && c.full_evictable_size() == 0);
  CHECK(c.mamba_protected_size() == 1 && c.mamba_evictable_size() == 0);
  auto r = c.evict(evict_params(100, 10));
  CHECK(r.num_tokens_evicted == 0 && r.mamba_num_evicted == 0);
  r = c.evict_for_alloc(h.demand_beyond_available(100, 10));
  CHECK(r.num_tokens_evicted == 0 && r.mamba_num_evicted == 0);
  CHECK(!c.reset());
  // A second lock on the same path protects nothing new.
  const auto again = c.inc_lock_ref(node);
  CHECK(again.delta == std::optional<std::int64_t>(0));
  c.dec_lock_ref(node, again.to_dec_params());
  CHECK(c.full_protected_size() == 3 && c.mamba_protected_size() == 1);
  CHECK(!c.dec_lock_ref(node, receipt.to_dec_params()).delta.has_value());
  CHECK(c.full_evictable_size() == 3 && c.mamba_evictable_size() == 1);
  CHECK(c.full_protected_size() == 0 && c.mamba_protected_size() == 0);
  CHECK(c.reset());
  CHECK(c.total_size() == 0 && c.node_count() == 1 && h.take().empty());
  CHECK(!c.contains(node));

  // Splitting a locked node copies the FULL lock to the new parent only.
  const auto locked = c.insert({1, 2, 3, 4}, {1, 2, 3, 4}, 1, 0).last_node;
  const auto lock = c.inc_lock_ref(locked);
  c.match_prefix({1, 2, 9});
  const auto parent = *c.node_view(locked).parent;
  CHECK(c.node_view(parent).full_lock_ref == 1);
  CHECK(c.node_view(parent).mamba_lock_ref == 0);
  CHECK(c.full_protected_size() == 4);
  c.dec_lock_ref(locked, lock.to_dec_params());
  CHECK(c.node_view(parent).full_lock_ref == 0);
  CHECK(c.full_evictable_size() == 4 && c.full_protected_size() == 0);

  bool threw = false;
  try {
    c.dec_lock_ref(locked, lock.to_dec_params());
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHECK(threw);

  // A receipt releases only the node its acquire anchored on.
  const auto receipt_on_locked = c.inc_lock_ref(locked);
  threw = false;
  try {
    c.dec_lock_ref(parent, receipt_on_locked.to_dec_params());
  } catch (const std::logic_error&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(c.node_view(locked).full_lock_ref == 1);  // nothing released
  c.dec_lock_ref(locked, receipt_on_locked.to_dec_params());
  CHECK(c.full_protected_size() == 0 && c.mamba_protected_size() == 0);
}

// Receipts that skip a component (skip_lock_components) leave it unlocked on
// acquire and untouched on release; skip_swa without an SWA component changes
// nothing.
void test_lock_receipt_skips() {
  namespace uc = qvac_grid::unified_cache;
  Harness h(64);
  auto& c = h.cache;
  const auto node = c.insert({1, 2, 3}, {10, 11, 12}, 7, 0).last_node;
  const auto receipt = c.inc_lock_ref(node, {uc::ComponentType::MAMBA});
  CHECK(receipt.skipped_lock_components ==
        (std::vector<uc::ComponentType>{uc::ComponentType::MAMBA}));
  CHECK(receipt.to_dec_params().skipped_lock_components == receipt.skipped_lock_components);
  CHECK(c.node_view(node).full_lock_ref == 1 && c.node_view(node).mamba_lock_ref == 0);
  CHECK(c.full_protected_size() == 3 && c.mamba_evictable_size() == 1);
  const auto plain = c.inc_lock_ref(node);
  CHECK(c.node_view(node).mamba_lock_ref == 1);
  c.dec_lock_ref(node, receipt.to_dec_params(), /*skip_swa=*/true);
  CHECK(c.node_view(node).full_lock_ref == 1 && c.node_view(node).mamba_lock_ref == 1);
  c.dec_lock_ref(node, plain.to_dec_params());
  CHECK(c.node_view(node).full_lock_ref == 0 && c.node_view(node).mamba_lock_ref == 0);
  CHECK(c.full_protected_size() == 0 && c.mamba_protected_size() == 0);
  CHECK(!c.supports_swa() && c.supports_mamba());
}

// evict() counts what this call evicted; evict_for_alloc() stops once the
// allocator can serve the demand, which can come earlier.
void test_evict_for_alloc_targets() {
  // An allocator that gains two units of capacity per freed KV slot (a pool
  // shared with a peer): the target is met after the first leaf.
  {
    Harness h(64);
    h.kv_scale = 2;
    auto& c = h.cache;
    c.insert({1, 1}, {10, 11}, 1, 0);
    c.insert({2, 2}, {20, 21}, 2, 0);
    c.insert({3, 3}, {30, 31}, 3, 0);
    auto r = c.evict_for_alloc(KVDemand{.full_tokens = 4});
    CHECK(r.num_tokens_evicted == 2 && r.mamba_num_evicted == 1);
    r = c.evict(evict_params(4, 0));
    CHECK(r.num_tokens_evicted == 4 && r.mamba_num_evicted == 2);
    CHECK(c.total_size() == 0);
  }
  // Frees held by an open free group do not raise the allocator's size: the
  // FULL walk runs out of victims because none supplies usable capacity.
  {
    Harness h(64);
    h.kv_scale = 2;
    h.free_group = true;
    auto& c = h.cache;
    c.insert({1, 1}, {10, 11}, 1, 0);
    c.insert({2, 2}, {20, 21}, 2, 0);
    c.insert({3, 3}, {30, 31}, 3, 0);
    const auto r = c.evict_for_alloc(KVDemand{.full_tokens = 4});
    CHECK(r.num_tokens_evicted == 6 && r.mamba_num_evicted == 3);
    h.free_group_end();
    CHECK(c.total_size() == 0);
  }
  // A reserve refill hides the first freed page. Stop at the first sufficient
  // victim, leaving the hottest leaf cached.
  {
    Harness h(64);
    h.kv_reserve = 2;
    auto& c = h.cache;
    c.insert({1, 1}, {10, 11}, 1, 0);
    c.insert({2, 2}, {20, 21}, 2, 0);
    const auto hot = c.insert({3, 3}, {30, 31}, 3, 0).last_node;
    const auto r = c.evict_for_alloc(KVDemand{.full_tokens = 2});
    CHECK(r.num_tokens_evicted == 4 && r.mamba_num_evicted == 2);
    CHECK(c.total_size() == 2 && c.contains(hot));
  }
  // A FULL cascade that already freed the mamba state skips MAMBA's walk.
  {
    Harness h(64);
    auto& c = h.cache;
    c.insert({1, 1}, {10, 11}, 1, 0);
    c.insert({2, 2}, {20, 21}, 2, 0);
    c.insert({3, 3}, {30, 31}, 3, 0);
    const auto r = c.evict_for_alloc(KVDemand{.full_tokens = 2, .state_slots = 1});
    CHECK(r.num_tokens_evicted == 2 && r.mamba_num_evicted == 1);
    CHECK(c.total_size() == 4 && c.total_mamba_size() == 2);
  }
  // evict() ignores absent components; evict_for_alloc rejects a window the
  // tree keeps no slot for (window_slot_of throws) even if an unrelated
  // capacity reader happens to be supplied.
  {
    Harness h(64);
    auto& c = h.cache;
    c.insert({1, 1}, {10, 11}, 1, 0);
    auto r = c.evict(evict_params(0, 0, 8));
    CHECK(r.num_tokens_evicted == 0 && r.swa_num_tokens_evicted == 0 && c.total_size() == 2);
    bool threw = false;
    try {
      c.evict_for_alloc(KVDemand{.window_tokens = {{"swa", 8}}});
    } catch (const std::logic_error&) {
      threw = true;
    }
    CHECK(threw && c.total_size() == 2);
    UnifiedRadixCache::AllocatorPort port;
    port.free_kv = [](const Kv&) {};
    port.free_mamba = [](std::int32_t) {};
    port.available_size = [] { return std::int64_t{0}; };
    port.swa_available_size = [] { return std::int64_t{0}; };
    port.mamba_available_size = [] { return std::int64_t{0}; };
    UnifiedRadixCache with_swa_allocator(port, full_mamba_params(1, 64));
    with_swa_allocator.insert({1, 1}, {10, 11}, 1, 0);
    threw = false;
    try {
      with_swa_allocator.evict_for_alloc(KVDemand{.window_tokens = {{"swa", 8}}});
    } catch (const std::out_of_range& error) {
      threw = std::string(error.what()) == "no window slot keeps sub-pool 'swa'";
    }
    CHECK(threw);
    CHECK(with_swa_allocator.total_size() == 2);
    // Only positive counts are demands: a negative demand asks nothing and
    // evicts nothing.
    r = with_swa_allocator.evict_for_alloc(KVDemand{.full_tokens = -4, .state_slots = -1});
    CHECK(r.num_tokens_evicted == 0 && r.mamba_num_evicted == 0);
    CHECK(with_swa_allocator.total_size() == 2);
    // A requested component's size reader is required.
    port.mamba_available_size = nullptr;
    UnifiedRadixCache without_mamba_size(port, full_mamba_params(1, 64));
    threw = false;
    try {
      without_mamba_size.evict_for_alloc(KVDemand{.state_slots = 1});
    } catch (const std::logic_error&) {
      threw = true;
    }
    CHECK(threw);
  }
}

// pool_available(FULL) is the allocator's owner_available_size(): an
// allocator keeping a window pool answers for its full-attention side,
// whatever components the tree keeps; any other with available_size().
void test_pool_available_owner_size() {
  std::int64_t full_side = 8;
  std::int64_t joint = 0;
  std::vector<Kv> kv_frees;
  UnifiedRadixCache::AllocatorPort port;
  port.free_kv = [&](const Kv& slots) {
    kv_frees.push_back(slots);
    full_side += static_cast<std::int64_t>(slots.size());
    joint += static_cast<std::int64_t>(slots.size());
  };
  port.free_mamba = [](std::int32_t) {};
  port.available_size = [&] { return joint; };
  port.full_available_size = [&] { return full_side; };
  port.swa_available_size = [&] { return joint; };
  port.mamba_available_size = [] { return std::int64_t{0}; };
  // Without window_pool_names the port is a single-pool allocator: FULL's
  // pool is available_size(), which is short.
  {
    kv_frees.clear();
    UnifiedRadixCache c(port, full_mamba_params(1, 64));
    CHECK(!c.allocator_port().has_window_pool());
    CHECK(c.allocator_port().owner_available_size() == joint);
    c.insert({1, 1}, {10, 11}, 1, 0);
    c.insert({2, 2}, {20, 21}, 2, 0);
    const auto r = c.evict_for_alloc(KVDemand{.full_tokens = 2});
    CHECK(r.num_tokens_evicted == 2 && kv_frees.size() == 1 && c.total_size() == 2);
  }
  // Bound to an allocator keeping the "swa" window pool: FULL's pool is the
  // full side, which already serves the demand.
  port.window_pool_names = {"swa"};
  full_side = 8;
  joint = 0;
  {
    kv_frees.clear();
    UnifiedRadixCache c(port, full_mamba_params(1, 64));
    CHECK(c.allocator_port().has_window_pool());
    CHECK(c.allocator_port().owner_available_size() == 8);
    c.insert({1, 1}, {10, 11}, 1, 0);
    const auto r = c.evict_for_alloc(KVDemand{.full_tokens = 8});
    CHECK(r.num_tokens_evicted == 0 && kv_frees.empty() && c.total_size() == 2);
    // The window allocator's evict_to_free_tokens demands the window too,
    // which this tree keeps no slot for: window_slot_of throws.
    bool threw = false;
    try {
      qvac_grid::evict_from_tree_cache(&c, 4);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    CHECK(threw && c.total_size() == 2);
  }
}

// sliding_window_size is the window component's; nullopt without one.
void test_sliding_window_size() {
  Harness h(64);
  CHECK(!h.cache.supports_swa() && !h.cache.sliding_window_size().has_value());
  qvac_grid::SWATokenToKVPoolAllocator alloc(64, 32, 4, /*need_sort=*/false);
  qvac_grid::CacheInitParams params;
  params.page_size = 4;
  params.tree_components = {qvac_grid::unified_cache::ComponentType::FULL,
                            qvac_grid::unified_cache::ComponentType::SWA};
  params.sliding_window_size = 6;
  UnifiedRadixCache c(UnifiedRadixCache::swa_allocator_port(alloc), params);
  CHECK(c.supports_swa() && c.sliding_window_size() == std::optional<std::int64_t>(6));
  CHECK(c.allocator_port().has_window_pool() &&
        c.allocator_port().window_pool_names == std::vector<std::string>{"swa"});
}

// evict_from_tree_cache over a single pool evicts until it can serve the
// tokens and gives no answer (nullopt).
void test_evict_from_tree_cache_single_pool() {
  Harness h(64);
  auto& c = h.cache;
  c.insert({1, 1}, {10, 11}, 1, 0);
  c.insert({2, 2}, {20, 21}, 2, 0);
  c.insert({3, 3}, {30, 31}, 3, 0);
  CHECK(!qvac_grid::evict_from_tree_cache(&c, 0).has_value() && c.total_size() == 6);
  // available_size() 0 < 3: KVDemand(full_tokens=3); the walk stops at the
  // first victim after which the pool serves 3 (two LRU leaves).
  CHECK(!qvac_grid::evict_from_tree_cache(&c, 3).has_value());
  CHECK(c.total_size() == 2 && h.kv_available() == 4);
  // Enough room: nothing evicted.
  CHECK(!qvac_grid::evict_from_tree_cache(&c, 4).has_value() && c.total_size() == 2);
  CHECK(!qvac_grid::evict_from_tree_cache(nullptr, 4).has_value());
  CHECK(!qvac_grid::evict_to_free_tokens(&c, c.allocator_port(), 6).has_value());
  CHECK(c.total_size() == 0);
  // A disabled cache shares no prefixes and is never asked.
  qvac_grid::CacheInitParams disabled = full_mamba_params(1, 64);
  disabled.disable = true;
  UnifiedRadixCache off(h.make_port(), disabled);
  CHECK(!qvac_grid::evict_from_tree_cache(&off, 100).has_value());
}

void test_extra_key_namespaces() {
  Harness h(64);
  auto& c = h.cache;
  c.insert({1, 2}, {10, 11}, 1, 0, "a");
  CHECK(c.match_prefix({1, 2}).full_kv_hit_length == 0);
  CHECK(c.match_prefix({1, 2}, "b").full_kv_hit_length == 0);
  const auto m = c.match_prefix({1, 2}, "a");
  CHECK(m.full_kv_hit_length == 2 && m.mamba_value == std::optional<std::int32_t>(1));
  const auto ins = c.insert({1, 2}, {20, 21}, 2, 0);
  CHECK(ins.prefix_len == 0 && !ins.mamba_exist && h.take().empty());
  CHECK(c.total_size() == 4);
}

void test_branching_seqlen_grid() {
  Harness h(4);
  auto& c = h.cache;
  c.insert({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, 1,
           0);
  auto m = c.match_prefix({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99});
  CHECK(m.full_kv_hit_length == 10 && m.device_indices.size() == 10);
  CHECK(!m.mamba_branching_seqlen.has_value());
  m = c.match_prefix({1, 2, 3, 4, 5, 6, 7, 8, 9, 50});
  CHECK(m.full_kv_hit_length == 9 && m.device_indices.empty());
  CHECK(m.mamba_branching_seqlen == std::optional<std::int64_t>(8));
}

// ---- FULL + SWA (a hybrid sliding-window model) ----
//
// Randomized FULL + SWA parity is qvac_grid_swa_radix_cache_differential;
// these are hand-derived scenarios on a real SWATokenToKVPoolAllocator at
// page 1, window 4.
qvac_grid::CacheInitParams full_swa_params(std::int64_t page_size, std::int64_t window) {
  qvac_grid::CacheInitParams params;
  params.page_size = page_size;
  params.tree_components = {qvac_grid::unified_cache::ComponentType::FULL,
                            qvac_grid::unified_cache::ComponentType::SWA};
  params.sliding_window_size = window;
  return params;
}

// A stale retirement cursor must not make recovery free the canonical FULL
// slots that the request already protects.
void test_swa_recovery_protected_prefix() {
  namespace uc = qvac_grid::unified_cache;
  for (const std::int64_t page : {1, 4, 64}) {
    qvac_grid::SWATokenToKVPoolAllocator alloc(64 * page, 40 * page, page, false);
    UnifiedRadixCache cache(UnifiedRadixCache::swa_allocator_port(alloc),
                           full_swa_params(page, 2 * page));
    std::vector<std::int64_t> key(4 * page);
    for (std::size_t i = 0; i < key.size(); ++i) key[i] = i + 1;
    const auto allocate = [&](std::int64_t length) {
      if (page == 1) return *alloc.alloc(length);
      return *alloc.alloc_extend(std::vector<std::int64_t>{0},
                                 std::vector<std::int64_t>{length},
                                 std::vector<std::int64_t>{-1}, length);
    };
    const auto original = allocate(4 * page);
    alloc.free_swa_segment(std::span(original).first(2 * page), 0);
    const Kv original32(original.begin(), original.end());
    qvac_grid::InsertParams first;
    first.key = key;
    first.value = original32;
    first.set_evicted_seqlen(uc::ComponentType::SWA, 2 * page);
    const auto inserted = cache.insert(first);
    std::optional<qvac_grid::TreeLock> lock = cache.lock(inserted.last_node);
    const auto fresh = allocate(3 * page);
    Kv incoming(original32.begin(), original32.begin() + page);
    incoming.insert(incoming.end(), fresh.begin(), fresh.end());
    qvac_grid::InsertParams recovery;
    recovery.key = key;
    recovery.value = incoming;
    recovery.prev_prefix_len = page;
    recovery.set_evicted_seqlen(uc::ComponentType::SWA, 0);
    const auto result = cache.insert(recovery);
    CHECK(cache.path_device_indices(result.last_node) == original32);
    CHECK(alloc.full_available_size() == 60 * page);
    CHECK(alloc.swa_available_size() == 37 * page);
    cache.unlock(lock);
  }
}

void test_swa_component() {
  using qvac_grid::SWATokenToKVPoolAllocator;
  namespace uc = qvac_grid::unified_cache;
  SWATokenToKVPoolAllocator alloc(64, 32, 1, /*need_sort=*/false);
  UnifiedRadixCache c(UnifiedRadixCache::swa_allocator_port(alloc), full_swa_params(1, 4));
  CHECK(c.supports_swa() && !c.supports_mamba());
  CHECK(c.sliding_window_size() == std::optional<std::int64_t>(4) && c.checkpoint_grid() == 0);

  // A request with 10 tokens whose SWA slots below 4 left its window.
  const std::vector<std::int64_t> slots64 = *alloc.alloc(10);
  const Kv slots(slots64.begin(), slots64.end());
  alloc.free_swa_segment(std::vector<std::int64_t>(slots64.begin(), slots64.begin() + 4), 0);
  const std::vector<std::int64_t> key{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  qvac_grid::InsertParams insert;
  insert.key = key;
  insert.value = slots;
  insert.set_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA, 4);
  const auto ins = c.insert(insert);
  // The leaf splits at the floor (an SWA tombstone above it) and is capped at
  // one window: [1..4] tombstone, [5, 6] and [7..10] with SWA.
  const auto leaf = ins.last_node;
  CHECK(ins.prefix_len == 0 && c.node_count() == 4);
  CHECK(c.node_view(leaf).key == (std::vector<std::int64_t>{7, 8, 9, 10}));
  CHECK(c.node_view(leaf).swa_value == (Kv{7, 8, 9, 10}));
  const auto capped = *c.node_view(leaf).parent;
  const auto top = *c.node_view(capped).parent;
  CHECK(c.node_view(capped).swa_value == (Kv{5, 6}));
  CHECK(!c.node_view(top).swa_value.has_value() && c.node_view(top).full_value == (Kv{1, 2, 3, 4}));
  CHECK(c.full_evictable_size() == 10 && c.swa_evictable_size() == 6 && c.total_aux_size() == 6);
  CHECK(c.lru_order(uc::ComponentType::SWA) == (std::vector<qvac_grid::RadixNodeId>{leaf, capped}));

  // Checkpoint adoption reads the inserted FULL path even through a retired
  // SWA prefix, and must not refresh the tree as another prefix match would.
  const auto access_time = c.node_view(leaf).last_access_time;
  CHECK(c.path_device_indices(leaf) == slots);
  CHECK(c.path_device_indices(top) == (Kv{1, 2, 3, 4}));
  CHECK(c.path_device_indices(c.root_id()).empty());
  CHECK(c.node_view(leaf).last_access_time == access_time);
  CHECK(c.lru_order(uc::ComponentType::SWA) == (std::vector<qvac_grid::RadixNodeId>{leaf, capped}));

  // A match needs a window of SWA above its end.
  auto m = c.match_prefix({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  CHECK(m.last_node == leaf && m.device_indices == slots && !m.swa_branching_seqlen.has_value());
  m = c.match_prefix({1, 2, 3, 4, 5, 6, 9});
  CHECK(m.last_node == c.root_id() && m.device_indices.empty() && m.full_kv_hit_length == 6);
  CHECK(m.swa_branching_seqlen == std::optional<std::int64_t>(6));

  // The window lock pins [leaf] (4 tokens) and stamps it; the early release
  // drops it, the full lock stays until the release with skip_swa.
  std::optional<qvac_grid::TreeLock> lock = c.lock(leaf);
  CHECK(lock->receipt.swa_uuid_for_lock == std::optional<std::int64_t>(2));
  CHECK(c.node_view(leaf).swa_uuid == lock->receipt.swa_uuid_for_lock);
  CHECK(c.node_view(leaf).swa_lock_ref == 1 && c.node_view(capped).swa_lock_ref == 0);
  CHECK(c.swa_protected_size() == 4 && c.full_protected_size() == 10);
  c.release_swa(lock);
  CHECK(lock->swa_released);
  CHECK(c.node_view(leaf).swa_lock_ref == 0 && c.swa_protected_size() == 0);
  CHECK(c.node_view(leaf).swa_value.has_value() && c.full_protected_size() == 10);
  // A repeated release cannot consume a different request's SWA lock.
  std::optional<qvac_grid::TreeLock> other_lock = c.lock(leaf);
  c.release_swa(lock);
  CHECK(c.node_view(leaf).swa_lock_ref == 1);
  c.unlock(lock);
  CHECK(c.node_view(leaf).swa_lock_ref == 1);
  c.unlock(other_lock);
  std::optional<qvac_grid::TreeLock> no_lock;
  c.release_swa(no_lock);
  c.unlock(no_lock);
  CHECK(c.full_protected_size() == 0 && c.node_view(leaf).full_lock_ref == 0);

  // SWA eviction tombstones the internal node first, then deletes the leaf.
  EvictParams swa_only;
  swa_only.swa_num_tokens = 2;
  auto r = c.evict(swa_only);
  CHECK(r.swa_num_tokens_evicted == 2 && r.num_tokens_evicted == 0);
  CHECK(!c.node_view(capped).swa_value.has_value() && alloc.swa_available_size() == 28);
  m = c.match_prefix({1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
  CHECK(m.last_node == leaf);  // the last window is still whole

  // A fresh insert over the SWA tombstones recovers them from its KV: the
  // nodes take its full slots and rebuild SWA; their old full slots, whose
  // SWA peers are gone, are freed full-only.
  const std::vector<std::int64_t> again64 = *alloc.alloc(6);
  const Kv again(again64.begin(), again64.end());
  CHECK(alloc.full_available_size() == 48 && alloc.swa_available_size() == 22);
  insert.key = std::span<const std::int64_t>(key).first(6);
  insert.value = again;
  insert.set_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA, 0);
  const auto recovered = c.insert(insert);
  CHECK(recovered.prefix_len == 6 && recovered.last_node == capped);
  CHECK(c.node_view(top).full_value == Kv(again.begin(), again.begin() + 4));
  CHECK(c.node_view(top).swa_value.has_value() && c.node_view(capped).swa_value.has_value());
  CHECK(c.swa_evictable_size() == 10 && alloc.full_available_size() == 54);
  CHECK(alloc.swa_available_size() == 22);

  // An allocation needing 4 SWA slots more than the pool holds: the LRU SWA
  // node is the leaf, which is deleted.
  r = c.evict_for_alloc(KVDemand{.window_tokens = {{"swa", alloc.swa_available_size() + 4}}});
  CHECK(r.swa_num_tokens_evicted == 4 && r.num_tokens_evicted == 4 && !c.contains(leaf));
  CHECK(alloc.full_available_size() == 58 && alloc.swa_available_size() == 26);

  // evict_from_tree_cache's SWA arm: each pool's shortfall.
  qvac_grid::evict_from_tree_cache(&c, 64);
  CHECK(c.total_size() == 0 && c.node_count() == 1);
  CHECK(alloc.full_available_size() == 64 && alloc.swa_available_size() == 32);

  // The SWA component needs a window and an SWA allocator; FULL comes first.
  const auto rejects = [](UnifiedRadixCache::AllocatorPort port, qvac_grid::CacheInitParams p) {
    try {
      UnifiedRadixCache bad(std::move(port), p);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  auto no_window = full_swa_params(1, 4);
  no_window.sliding_window_size.reset();
  CHECK(rejects(UnifiedRadixCache::swa_allocator_port(alloc), no_window));
  CHECK(rejects(UnifiedRadixCache::AllocatorPort{}, full_swa_params(1, 4)));
  auto swa_first = full_swa_params(1, 4);
  swa_first.tree_components = {uc::ComponentType::SWA, uc::ComponentType::FULL};
  CHECK(rejects(UnifiedRadixCache::swa_allocator_port(alloc), swa_first));
}

// ---- UnifiedTreeCore insert barriers ----
//
// FULL + MAMBA only emit deferrable FreeDeviceKV actions, so their inserts
// run to completion in one step. A component that emits a non-deferrable
// (component-routed) action suspends the insert at the end of that step and
// flushes every pending action; resume_insert continues it. A probe
// component in the SWA slot exercises that path on the tree core alone.
namespace uc = qvac_grid::unified_cache;

class BarrierProbe final : public uc::TreeComponent {
 public:
  BarrierProbe(UnifiedRadixCache& cache, const qvac_grid::CacheInitParams& params)
      : uc::TreeComponent(uc::ComponentType::SWA, cache, params) {}
  bool emit_on_overlap = false;
  bool emit_on_commit = false;
  std::int32_t next_tag = 1000;

  uc::MatchValidator create_match_validator(bool) override {
    return [](const uc::UnifiedTreeNode&) { return true; };
  }
  std::int64_t update_component_on_insert_overlap(
      uc::UnifiedTreeNode&, std::int64_t prefix_len, std::int64_t, std::span<const std::int32_t>,
      const qvac_grid::InsertParams&, qvac_grid::UnifiedInsertResult&,
      std::vector<uc::CacheAction>& cache_actions) override {
    if (emit_on_overlap) cache_actions.emplace_back(tagged());
    return prefix_len;
  }
  void commit_insert_component_data(uc::UnifiedTreeNode&, bool, const qvac_grid::InsertParams&,
                                    qvac_grid::UnifiedInsertResult&,
                                    std::vector<uc::CacheAction>& cache_actions) override {
    if (emit_on_commit) cache_actions.emplace_back(tagged());
  }
  void redistribute_on_node_split(uc::UnifiedTreeNode&, uc::UnifiedTreeNode&) override {}
  std::pair<std::int64_t, std::int64_t> evict_component(uc::UnifiedTreeNode&, uc::ComponentFrees&, uc::HostComponentFrees&,
                                                        uc::EvictLayer) override {
    return {0, 0};
  }
  void acquire_component_lock(uc::UnifiedTreeNode&, qvac_grid::IncLockRefResult&, bool = false) override {}
  void release_component_lock(uc::UnifiedTreeNode&, const qvac_grid::DecLockRefParams&, bool = false) override {}

 protected:
  void evict_device_start_impl(std::int64_t) override {}
  uc::DeviceEvictionStep evict_device_next_node_impl(uc::Tracker&,
      uc::ComponentFrees&, uc::HostComponentFrees&) override {
    return {};
  }
  void evict_device_end_impl() override {}

 private:
  uc::CacheAction tagged() {
    return uc::FreeComponentDeviceSlot{{{next_tag++}}, uc::ComponentType::SWA};
  }
};

// "kv:a,b" for FreeDeviceKV, "swa:t" for the probe's component action.
std::vector<std::string> describe(const std::vector<uc::CacheAction>& actions) {
  std::vector<std::string> out;
  for (const auto& action : actions) {
    std::string text;
    if (const auto* kv = std::get_if<uc::FreeDeviceKV>(&action)) {
      text = "kv:";
      for (const auto& tensor : kv->indices) {
        for (std::size_t i = 0; i < tensor.size(); ++i) {
          text += (i ? "," : "") + std::to_string(tensor[i]);
        }
      }
    } else if (const auto* slot = std::get_if<uc::FreeComponentDeviceSlot>(&action)) {
      text = std::string(uc::to_string(slot->component_type)) + ":" +
             std::to_string(slot->indices.at(0).at(0));
    } else {
      text = "other";
    }
    out.push_back(text);
  }
  return out;
}

void test_tree_core_insert_barriers() {
  UnifiedRadixCache owner(UnifiedRadixCache::AllocatorPort{}, full_mamba_params(1, 1));  // components' cache
  qvac_grid::CacheInitParams params;
  params.page_size = 1;
  params.tree_components = {uc::ComponentType::FULL, uc::ComponentType::SWA};
  uc::FullComponent full(owner, params);
  BarrierProbe probe(owner, params);
  uc::UnifiedTreeCore core(params, {&full, &probe});
  using Strings = std::vector<std::string>;
  const auto insert_params = [](const std::vector<std::int64_t>& key,
                                const std::vector<std::int32_t>& value) {
    qvac_grid::InsertParams p;
    p.key = key;
    p.value = value;
    return p;
  };

  // A commit-step component action is a barrier: the step's actions come
  // back without a result, and the TAIL step finishes on resume.
  probe.emit_on_commit = true;
  const std::vector<std::int64_t> k1{1, 2, 3, 4};
  const std::vector<std::int32_t> v1{10, 11, 12, 13};
  auto step = core.begin_insert(insert_params(k1, v1));
  CHECK(!step.result.has_value() && core.has_ongoing_insert());
  CHECK(describe(step.actions) == (Strings{"swa:1000"}));
  bool threw = false;
  try {
    core.begin_insert(insert_params(k1, v1));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);  // one insert walk at a time
  step = core.resume_insert();
  CHECK(step.result.has_value() && step.actions.empty() && !core.has_ongoing_insert());
  CHECK(step.result->prefix_len == 0);
  const auto leaf = step.result->last_node;

  // A walk-step component action flushes the deferred duplicate free emitted
  // with it, in emission order; the commit's action is its own barrier.
  probe.emit_on_overlap = true;
  const std::vector<std::int64_t> k2{1, 2, 3, 4, 5, 6};
  const std::vector<std::int32_t> v2{20, 21, 22, 23, 24, 25};
  step = core.begin_insert(insert_params(k2, v2));
  CHECK(!step.result.has_value());
  CHECK(describe(step.actions) == (Strings{"swa:1001", "kv:20,21,22,23"}));
  step = core.resume_insert();
  CHECK(!step.result.has_value());
  CHECK(describe(step.actions) == (Strings{"swa:1002"}));
  step = core.resume_insert();
  CHECK(step.result.has_value() && step.actions.empty());
  CHECK(step.result->prefix_len == 4 && step.result->last_node != leaf);

  // Deferrable actions alone batch until the insert completes.
  probe.emit_on_overlap = false;
  probe.emit_on_commit = false;
  const std::vector<std::int64_t> k3{1, 2, 3, 4, 5, 6, 7, 8};
  const std::vector<std::int32_t> v3{30, 31, 32, 33, 34, 35, 36, 37};
  step = core.begin_insert(insert_params(k3, v3));
  CHECK(step.result.has_value() && !core.has_ongoing_insert());
  CHECK(describe(step.actions) == (Strings{"kv:30,31,32,33", "kv:34,35"}));
  CHECK(step.result->prefix_len == 6);

  // end_insert abandons a suspended walk and hands back what is pending.
  probe.emit_on_commit = true;
  const std::vector<std::int64_t> k4{9, 9};
  const std::vector<std::int32_t> v4{40, 41};
  step = core.begin_insert(insert_params(k4, v4));
  CHECK(!step.result.has_value() && core.has_ongoing_insert());
  CHECK(core.end_insert().empty() && !core.has_ongoing_insert());
  CHECK(core.end_insert().empty());  // idempotent

  // ComponentFrees keeps first-append order across components.
  uc::ComponentFrees frees;
  frees[uc::ComponentType::MAMBA].push_back({7});
  frees[uc::ComponentType::FULL].push_back({1, 2});
  frees[uc::ComponentType::MAMBA].push_back({8});
  CHECK(frees.size() == 2);
  CHECK(frees.entry(0).first == uc::ComponentType::MAMBA && frees.entry(0).second.size() == 2);
  CHECK(frees.entry(1).first == uc::ComponentType::FULL);
  std::vector<std::pair<uc::ComponentType, std::size_t>> drained;
  frees.drain([&](uc::ComponentType ct, std::vector<uc::IndexTensor>&& indices) {
    drained.emplace_back(ct, indices.size());
  });
  CHECK(frees.empty());
  CHECK((drained == std::vector<std::pair<uc::ComponentType, std::size_t>>{
                        {uc::ComponentType::MAMBA, 2}, {uc::ComponentType::FULL, 1}}));
}

// ---- UnifiedTreeCore lock release with an SWA component ----
//
// After an early SWA release, dec_lock_ref(skip_swa=true) leaves SWA and
// every component whose internal-node eviction priority is below SWA's
// (MAMBA) alone. A probe in the SWA slot with SWA's priorities records its
// calls.
class LockProbe final : public uc::TreeComponent {
 public:
  LockProbe(UnifiedRadixCache& cache, const qvac_grid::CacheInitParams& params)
      : uc::TreeComponent(uc::ComponentType::SWA, cache, params) {}
  int acquired = 0;
  int released = 0;

  uc::MatchValidator create_match_validator(bool) override {
    return [](const uc::UnifiedTreeNode&) { return true; };
  }
  void redistribute_on_node_split(uc::UnifiedTreeNode&, uc::UnifiedTreeNode&) override {}
  std::pair<std::int64_t, std::int64_t> evict_component(uc::UnifiedTreeNode&, uc::ComponentFrees&, uc::HostComponentFrees&,
                                                        uc::EvictLayer) override {
    return {0, 0};
  }
  int eviction_priority(bool is_leaf) const override { return is_leaf ? 0 : 1; }
  void acquire_component_lock(uc::UnifiedTreeNode&, qvac_grid::IncLockRefResult& result, bool = false) override {
    ++acquired;
    result.swa_uuid_for_lock = 42;
  }
  void release_component_lock(uc::UnifiedTreeNode&,
                              const qvac_grid::DecLockRefParams& params, bool = false) override {
    CHECK(params.swa_uuid_for_lock == std::optional<std::int64_t>(42));
    ++released;
  }

 protected:
  void evict_device_start_impl(std::int64_t) override {}
  uc::DeviceEvictionStep evict_device_next_node_impl(uc::Tracker&,
      uc::ComponentFrees&, uc::HostComponentFrees&) override {
    return {};
  }
  void evict_device_end_impl() override {}
};

void test_tree_core_release_skip_swa() {
  UnifiedRadixCache owner(UnifiedRadixCache::AllocatorPort{}, full_mamba_params(1, 1));  // components' cache
  qvac_grid::CacheInitParams params;
  params.page_size = 1;
  params.mamba_cache_chunk_size = 1;
  params.tree_components = {uc::ComponentType::FULL, uc::ComponentType::SWA,
                            uc::ComponentType::MAMBA};
  uc::FullComponent full(owner, params);
  LockProbe swa(owner, params);
  uc::MambaComponent mamba(owner, params);
  uc::UnifiedTreeCore core(params, {&full, &swa, &mamba});
  qvac_grid::InsertParams insert;
  const std::vector<std::int64_t> key{1, 2};
  const std::vector<std::int32_t> value{10, 11};
  insert.key = key;
  insert.value = value;
  insert.mamba_value = 5;
  auto step = core.begin_insert(insert);
  CHECK(step.result.has_value());
  CHECK(core.end_insert().empty());
  const auto node = step.result->last_node;
  const auto& view = *core.node_by_id(node);

  auto receipt = core.inc_lock_ref(node);
  CHECK(swa.acquired == 1 && receipt.swa_uuid_for_lock == std::optional<std::int64_t>(42));
  CHECK(view.component(uc::ComponentType::FULL).lock_ref == 1);
  CHECK(view.component(uc::ComponentType::MAMBA).lock_ref == 1);
  // skip_swa: FULL alone is released.
  core.dec_lock_ref(node, receipt.to_dec_params(), /*skip_swa=*/true);
  CHECK(swa.released == 0);
  CHECK(view.component(uc::ComponentType::FULL).lock_ref == 0);
  CHECK(view.component(uc::ComponentType::MAMBA).lock_ref == 1);

  // A plain release takes back all three, auxiliaries first.
  receipt = core.inc_lock_ref(node);
  core.dec_lock_ref(node, receipt.to_dec_params());
  CHECK(swa.released == 1);
  CHECK(view.component(uc::ComponentType::FULL).lock_ref == 0);
  CHECK(view.component(uc::ComponentType::MAMBA).lock_ref == 1);  // the early-released one

  // A receipt that skipped SWA leaves it on release too.
  receipt = core.inc_lock_ref(node, {uc::ComponentType::SWA});
  CHECK(swa.acquired == 2 && !receipt.swa_uuid_for_lock.has_value());
  core.dec_lock_ref(node, receipt.to_dec_params());
  CHECK(swa.released == 1);
  CHECK(view.component(uc::ComponentType::MAMBA).lock_ref == 1);
}

}  // namespace


// page_size > 1: whole-page keys and page-keyed children, as the
// differential replays at pages 4-128 check.
void test_page_size() {
  Harness h(/*grid=*/8, /*page_size=*/4);
  auto& c = h.cache;
  CHECK(c.page_size() == 4 && c.checkpoint_grid() == 8);

  // A partial tail page is dropped: key and value are floored to 8 tokens.
  auto ins = c.insert({1, 2, 3, 4, 5, 6, 7, 8, 9, 10},
                      {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}, 100, 0);
  CHECK(ins.prefix_len == 0 && !ins.mamba_exist);
  const auto first = ins.last_node;
  CHECK(c.node_view(first).key == (std::vector<std::int64_t>{1, 2, 3, 4, 5, 6, 7, 8}));
  CHECK(c.node_view(first).full_value == (Kv{10, 11, 12, 13, 14, 15, 16, 17}));
  CHECK(c.total_size() == 8);

  // Shorter than a page: empty match, no time tick on the tree.
  const double root_time = c.node_view(c.root_id()).last_access_time;
  auto m = c.match_prefix({1, 2, 3});
  CHECK(m.last_node == c.root_id() && m.full_kv_hit_length == 0);
  CHECK(c.node_view(c.root_id()).last_access_time == root_time);

  // Divergence inside the second page: the hit and the split are floored to
  // the first page.
  m = c.match_prefix({1, 2, 3, 4, 5, 6, 9, 9});
  CHECK(m.full_kv_hit_length == 4);
  CHECK(m.last_node == c.root_id());
  CHECK(!m.mamba_branching_seqlen.has_value());  // floor(4 / 8) * 8 == 0
  const auto prefix = *c.node_view(first).parent;
  CHECK(c.node_view(prefix).key == (std::vector<std::int64_t>{1, 2, 3, 4}));
  CHECK(c.node_view(first).key == (std::vector<std::int64_t>{5, 6, 7, 8}));

  // A sibling page with the same first token is a separate child of root.
  ins = c.insert({1, 2, 3, 9, 1, 1, 1, 1}, {20, 21, 22, 23, 24, 25, 26, 27}, 101, 0);
  CHECK(ins.prefix_len == 0);
  CHECK(c.node_view(c.root_id()).children.size() == 2);

  // Below one page after flooring, no mamba value is needed (the insert
  // returns before the commit check).
  ins = c.insert({7, 7}, {1, 1}, std::nullopt, 0);
  CHECK(ins.mamba_exist && ins.last_node == c.root_id());
  CHECK(h.take().empty());

  // Eviction releases whole leaves, i.e. page multiples.
  const auto evicted = c.evict(evict_params(1, 0));
  CHECK(evicted.num_tokens_evicted > 0 && evicted.num_tokens_evicted % 4 == 0);

  // The checkpoint grid is lcm(chunk, page).
  Harness q(/*grid=*/64, /*page_size=*/48);
  CHECK(q.cache.checkpoint_grid() == 192);
}

int main() {
  test_split_match_insert_duplicates();
  test_full_eviction_lru_order();
  test_partial_match_preserves_suffix_lru();
  test_mamba_eviction_tombstone_then_leaf();
  test_locks_and_reset();
  test_lock_receipt_skips();
  test_evict_for_alloc_targets();
  test_pool_available_owner_size();
  test_sliding_window_size();
  test_evict_from_tree_cache_single_pool();
  test_extra_key_namespaces();
  test_branching_seqlen_grid();
  test_swa_recovery_protected_prefix();
  test_swa_component();
  test_page_size();
  test_tree_core_insert_barriers();
  test_tree_core_release_skip_swa();
  if (g_failures != 0) {
    std::cerr << "unified_radix_cache_smoke: " << g_failures << " failure(s)\n";
    return EXIT_FAILURE;
  }
  std::cout << "unified_radix_cache_smoke: OK\n";
  return EXIT_SUCCESS;
}
