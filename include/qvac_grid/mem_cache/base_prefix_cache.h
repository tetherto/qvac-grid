#pragma once

#include "qvac_grid/mem_cache/kv_demand.h"
#include "qvac_grid/mem_cache/unified_cache/cache_action.h"

// The parameter and result types that the unified radix cache
// (UnifiedRadixCache, its UnifiedTreeCore and tree components) passes around,
// restricted to the fields the supported configuration reads. The
// BasePrefixCache exposes the shared tree interface; HybridPrefixCache drives
// request lifecycle and allocation around it.
//
// Pruned fields belong to features that are off here:
// storage, sessions and priority write-through.
// Host lock receipts are present for the internal tree integration. A key
// is a token span plus an extra_key namespace (an empty extra_key means no
// namespace).

#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/unified_cache/component_type.h"

namespace qvac_grid {

using RadixNodeId = std::uint64_t;

struct HybridCacheRequest;

// One admission attempt of a request (retraction advances attempt_id), the
// key of its prefetch state.
struct CacheRequestHandle {
  std::string rid;
  std::int64_t attempt_id = 0;
  auto operator<=>(const CacheRequestHandle&) const = default;
};

// Cache-mode admission may defer an in-flight anchor.
struct InitLoadBackParams {
  RadixNodeId best_match_node = 0;
  std::int64_t host_hit_length = 0;
  std::optional<std::int64_t> mem_quota;
  HybridCacheRequest* req = nullptr;
};

// The match never copies a recurrent state: the copy-on-write slot
// allocation is the caller's (HybridPrefixCache's) job, from
// UnifiedMatchResult::mamba_value.
struct MatchPrefixParams {
  std::span<const std::int64_t> key;
  std::string_view extra_key;
};

// The result of UnifiedRadixCache::match_prefix (node-id based).
struct UnifiedMatchResult {
  // FULL values concatenated up to last_node.
  std::vector<std::int32_t> device_indices;
  // The last device node: deepest device-resident boundary all
  // components accept (FULL value, recurrent state or trailing SWA window).
  // Root on a miss. best_match_node may extend farther into the host tier.
  RadixNodeId last_node = 0;
  // The best host-aware boundary, kept apart from last_node, which the
  // scheduler locks on device.
  RadixNodeId last_host_node = 0;
  RadixNodeId best_match_node = 0;
  std::optional<RadixNodeId> last_visited_node_id;
  std::int64_t host_hit_length = 0;
  std::int64_t mamba_host_hit_length = 0;
  std::array<std::int64_t, unified_cache::kNumComponentTypes> window_host_hit_lengths{};
  // Whole matched FULL length, including a partial (split) edge.
  std::int64_t full_kv_hit_length = 0;
  // last_node's mamba slot (the copy-on-write source), if any.
  std::optional<std::int32_t> mamba_value;
  // The largest multiple of the checkpoint grid within full_kv_hit_length, if
  // it is strictly longer than device_indices.
  std::optional<std::int64_t> mamba_branching_seqlen;
  // The largest page multiple within full_kv_hit_length, if it is strictly
  // longer than device_indices (the FULL hit reaches past the last reusable
  // SWA window).
  std::optional<std::int64_t> swa_branching_seqlen;
  std::vector<unified_cache::CacheAction> cache_actions;
};

// key and value must outlive the insert (UnifiedRadixCache::insert pumps the
// whole resumable walk).
struct InsertParams {
  std::span<const std::int64_t> key;
  std::span<const std::int32_t> value;
  std::string_view extra_key;
  // Tokens that earlier chunk inserts already counted.
  std::int64_t inserted_len = 0;
  // One recurrent-state slot.
  std::optional<std::int32_t> mamba_value;
  std::int64_t prev_prefix_len = 0;
  // InsertParams.component_evicted_seqlens: each component names its own retired prefix.
  // Indexed by component type.
  std::array<std::int64_t, unified_cache::kNumComponentTypes> component_evicted_seqlens{};
  [[nodiscard]] std::int64_t get_evicted_seqlen(unified_cache::ComponentType type) const {
    return component_evicted_seqlens.at(unified_cache::index_of(type));
  }
  void set_evicted_seqlen(unified_cache::ComponentType type, std::int64_t length) {
    component_evicted_seqlens.at(unified_cache::index_of(type)) = length;
  }
  // the SWA branching point the request inserts up to, if any;
  // UnifiedInsertResult::swa_branch_inserted reports whether the key reached
  // it.
  std::optional<std::int64_t> swa_branching_seqlen;
  bool track_adopted_ranges = false;
};

struct UnifiedInsertResult {
  std::int64_t prefix_len = 0;  // tokens of the key already present
  bool mamba_exist = false;     // target node already had a mamba value
  RadixNodeId last_node = 0;    // node ending at the inserted key (last_device_node)
  bool swa_branch_inserted = false;
  using AdoptedRanges = std::map<unified_cache::ComponentType,
      std::vector<std::pair<std::int64_t, std::int64_t>>>;
  std::optional<AdoptedRanges> adopted_ranges;
  // Host-insert fields (UnifiedTreeCore::insert_host): the key length, the
  // node now holding the fetched suffix, a refill dropped below an un-backed
  // node, and the split actions of the walk.
  std::int64_t total_len = 0;
  std::optional<RadixNodeId> inserted_host_node;
  bool host_insert_dropped = false;
  std::vector<unified_cache::CacheAction> cache_actions;

  // Only the most recent span merges.
  void record_adopted_range(unified_cache::ComponentType component,
                            std::int64_t start, std::int64_t end) {
    if (!adopted_ranges || start >= end) return;
    auto& ranges = (*adopted_ranges)[component];
    if (!ranges.empty() && start <= ranges.back().second) {
      ranges.back().first = std::min(ranges.back().first, start);
      ranges.back().second = std::max(ranges.back().second, end);
    } else ranges.emplace_back(start, end);
  }
};

// What to evict per component.
// UnifiedRadixCache::evict reads the counts as quotas (each component's walk
// stops once this call evicted that many of it); evict_for_alloc takes the
// allocation's KVDemand instead.
struct EvictParams {
  std::int64_t num_tokens = 0;      // FULL KV tokens
  std::int64_t swa_num_tokens = 0;  // SWA KV tokens (an SWA component's)
  std::int64_t mamba_num = 0;       // recurrent states
};

// What the call evicted per component, cascades included.
struct EvictResult {
  std::int64_t num_tokens_evicted = 0;
  std::int64_t swa_num_tokens_evicted = 0;
  std::int64_t mamba_num_evicted = 0;
};

// The receipt a release replays.
// The defaults mean nothing was acquired, so a lost receipt under-releases.
// Only the SWA component sets a device lock uuid, so one field holds it.
// Host receipts distinguish an absent component from a root-reaching boundary.
using HostLockUuids = std::array<std::optional<std::optional<std::int64_t>>,
                                 unified_cache::kNumComponentTypes>;

struct DecLockRefParams {
  // The node the acquire anchored on; nullopt only for a receipt that never
  // came from an acquire.
  std::optional<RadixNodeId> node_id;
  // The SWA window-lock boundary uuid; nullopt means root.
  std::optional<std::int64_t> swa_uuid_for_lock;
  // The components the acquire left untaken; the release leaves them too.
  std::vector<unified_cache::ComponentType> skipped_lock_components;
  HostLockUuids component_host_lock_uuids{};
};

// Keeps the acquire receipt with its anchor; releasing the SWA window early
// must not release it again at finish.
struct TreeLock {
  RadixNodeId node;
  DecLockRefParams receipt;
  bool swa_released = false;
};

// dec_lock_ref leaves delta unset.
struct DecLockRefResult {
  std::optional<std::int64_t> delta;
};

// The lock receipt.
struct IncLockRefResult {
  // FULL tokens the acquire moved from evictable to protected.
  std::optional<std::int64_t> delta;
  std::optional<RadixNodeId> node_id;
  // The SWA window-lock boundary uuid (set by
  // SWAComponent::acquire_component_lock).
  std::optional<std::int64_t> swa_uuid_for_lock;
  std::vector<unified_cache::ComponentType> skipped_lock_components;
  HostLockUuids component_host_lock_uuids{};

  // base_prefix_cache.py IncLockRefResult.to_dec_params.
  [[nodiscard]] DecLockRefParams to_dec_params() const {
    return DecLockRefParams{node_id, swa_uuid_for_lock, skipped_lock_components,
                            component_host_lock_uuids};
  }
};

// Device prefix-cache contract.
// Host/storage/session extensions remain unsupported by this runtime.
class BasePrefixCache {
 public:
  virtual ~BasePrefixCache() = default;
  virtual bool reset() = 0;
  virtual UnifiedMatchResult match_prefix(const MatchPrefixParams& params) = 0;
  virtual UnifiedInsertResult insert(const InsertParams& params) = 0;
  virtual EvictResult evict(const EvictParams& params) = 0;
  virtual EvictResult evict_for_alloc(const KVDemand& demand) = 0;
  virtual IncLockRefResult inc_lock_ref(
      RadixNodeId node,
      const std::vector<unified_cache::ComponentType>& skip = {}) = 0;
  virtual DecLockRefResult dec_lock_ref(RadixNodeId node, const DecLockRefParams& params,
                                       bool skip_swa = false) = 0;
  [[nodiscard]] virtual bool supports_swa() const noexcept { return false; }
  [[nodiscard]] virtual bool supports_mamba() const noexcept { return false; }
  [[nodiscard]] virtual bool supports_prefix_sharing() const noexcept = 0;
  [[nodiscard]] virtual std::int64_t full_evictable_size() const = 0;
  [[nodiscard]] virtual std::int64_t full_protected_size() const = 0;
  [[nodiscard]] virtual std::int64_t total_size() const = 0;
};

}  // namespace qvac_grid
