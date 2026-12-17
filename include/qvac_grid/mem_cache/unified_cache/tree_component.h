#pragma once

// ComponentData and the TreeComponent hooks a UnifiedTreeCore drives.
//
// Hooks (what FULL, MAMBA and SWA implement for the tree):
//   node_has_component_data, value_len, refresh_lru, create_match_validator,
//   finalize_match_result_in_tree_core, finalize_match_result_in_cache,
//   update_component_on_insert_overlap, recover_after_unevict,
//   commit_insert_component_data, redistribute_on_node_split,
//   evict_component, eviction_priority, evict_device_{start,next_node,end},
//   acquire_component_lock, release_component_lock, apply_component_action,
//   needs_incremental_backup, build_hicache_transfers, commit_hicache_transfer (CPU tier),
//   and SWA's release_window_lock (a default that throws here).
//   update_component_on_insert_overlap and recover_after_unevict are only
//   overridden by SWA.
//
//   prepare_prefetch, alloc_prefetch_staging (storage prefetch staging).
//
// Omitted, with the features they serve (none is enabled here):
//   HiCache: has_host_value_only;
//   buffer-only host memory mode: the buffer_* hooks;
//   external cache linker: build_external_linker_transfer,
//     update_external_linker_load;
//   session radix cache: ComponentData's session references, the session leaf
//     index and coverage hooks, the atomic leaf-eviction check;
//   request-lifecycle hooks (prepare_for_caching_req,
//     cleanup_after_caching_req, free_out_of_window_slots): the request
//     cache (HybridPrefixCache) caches finished and unfinished requests
//     itself and calls UnifiedRadixCache directly.

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include <variant>
#include <stdexcept>

#include "qvac_grid/mem_cache/base_prefix_cache.h"
#include "qvac_grid/mem_cache/cache_init_params.h"
#include "qvac_grid/mem_cache/host_pool_group.h"
#include "qvac_grid/mem_cache/unified_cache/cache_action.h"
#include "qvac_grid/mem_cache/unified_cache/component_type.h"

namespace qvac_grid {
class UnifiedRadixCache;
struct PoolTransferResult;
}

namespace qvac_grid::unified_cache {

class UnifiedTreeCore;
struct UnifiedTreeNode;

// Host indices are int64 like the host pools.
using HostIndexTensor = std::vector<std::int64_t>;

struct ComponentData {
  // Device indices into the component's pool; nullopt is a tombstone.
  std::optional<IndexTensor> value;
  std::int64_t lock_ref = 0;
  // metadata["uuid"]: the SWA window-lock boundary stamp
  // (next_component_uuid); the only metadata key outside HiCache.
  std::optional<std::int64_t> uuid;
  std::optional<HostIndexTensor> host_value;
  std::int64_t host_lock_ref = 0;
  std::optional<std::int64_t> host_uuid;
};

// Both tiers return independently owned frees; ALL (device + host) is what a
// node deletion passes.
enum class EvictLayer : std::uint8_t {
  DEVICE = 1,
  HOST = 2,
  ALL = 3,
};

// Whether target includes layer (a bit-flag test).
[[nodiscard]] constexpr bool has_layer(EvictLayer target, EvictLayer layer) noexcept {
  return (static_cast<std::uint8_t>(target) & static_cast<std::uint8_t>(layer)) != 0;
}

enum class LRURefreshPhase : std::uint8_t {
  WALKDOWN,    // touching a node while walking through the tree
  MATCH_END,   // end of a successful prefix match
  INSERT_END,  // after a new/updated leaf is committed
};

// Evicted counts per component type.
using Tracker = std::array<std::int64_t, kNumComponentTypes>;

// Frees per component type, with keys in first-append order, which is the
// order the cache drains them in. At most one entry per component type, kept
// inline.
template <class Tensor>
class BasicComponentFrees {
 public:
  using Entry = std::pair<ComponentType, std::vector<Tensor>>;

  // device_frees[component_type]: the list, created on first access.
  std::vector<Tensor>& operator[](ComponentType component_type) {
    for (std::size_t i = 0; i < size_; ++i) {
      if (entries_[i].first == component_type) return entries_[i].second;
    }
    Entry& entry = entries_[size_++];
    entry.first = component_type;
    return entry.second;
  }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }
  [[nodiscard]] const Entry& entry(std::size_t index) const { return entries_.at(index); }
  // Hands each entry to visit(component_type, indices&&) in first-append
  // order, leaving this empty.
  template <typename Visit>
  void drain(Visit&& visit) {
    const std::size_t count = size_;
    size_ = 0;
    for (std::size_t i = 0; i < count; ++i) {
      std::vector<Tensor> indices = std::move(entries_[i].second);
      entries_[i].second.clear();
      visit(entries_[i].first, std::move(indices));
    }
  }

 private:
  std::array<Entry, kNumComponentTypes> entries_{};
  std::size_t size_ = 0;
};

using ComponentFrees = BasicComponentFrees<IndexTensor>;
using HostComponentFrees = BasicComponentFrees<HostIndexTensor>;

// The match result inside the tree core, where the boundary nodes are still
// node pointers (the match post-processing converts them to node ids after
// the finalizers run).
struct TreeMatchResult {
  std::vector<CacheAction> cache_actions;
  std::vector<std::int32_t> device_indices;
  UnifiedTreeNode* last_device_node = nullptr;
  UnifiedTreeNode* last_host_node = nullptr;
  UnifiedTreeNode* best_match_node = nullptr;
  std::optional<RadixNodeId> last_visited_node_id;
  std::int64_t host_hit_length = 0;
  std::int64_t mamba_host_hit_length = 0;
  std::array<std::int64_t, kNumComponentTypes> window_host_hit_lengths{};
  std::int64_t full_kv_hit_length = 0;
  std::optional<std::int64_t> mamba_branching_seqlen;
  std::optional<std::int64_t> swa_branching_seqlen;
};

// The per-match predicate create_match_validator returns (it may carry
// state across the nodes of one match).
// Transfer phases: D->H, H->D, H->storage and storage->H (only components with
// storage hooks plan the storage phases; others return nothing).
enum class CacheTransferPhase { BACKUP_HOST, LOAD_BACK, BACKUP_STORAGE, PREFETCH };
using ComponentTransfers = std::map<ComponentType, std::vector<PoolTransfer>>;

using MatchValidator = std::function<bool(const UnifiedTreeNode&)>;

// An internal tombstone pauses for a host backup.
struct InternalStateBackup {
  RadixNodeId node_id;
  std::int64_t num_tokens;
};
using DeviceEvictionStep = std::variant<std::monostate, RadixNodeId, InternalStateBackup>;

// A request allocation returned if load-back fails.
struct PrepareLoadBackResult {
  std::optional<std::int32_t> allocated_mamba_slot;
};

// Host staging a prefetch needs.
struct PreparePrefetchResult {
  std::int64_t staging_tokens = 0;
};

// build_hicache_transfers / commit_hicache_transfer arguments of the PREFETCH
// phase (the anchor node is the prefetch's last host node).
struct PrefetchTransferArgs {
  std::int64_t prefetch_tokens = 0;
  std::int64_t staging_tokens = 0;
};
struct PrefetchCommitArgs {
  UnifiedInsertResult* insert_result = nullptr;
  const PoolTransferResult* pool_storage_result = nullptr;
};

class TreeComponent {
 public:
  TreeComponent(ComponentType component_type, UnifiedRadixCache& cache,
                const CacheInitParams& params);
  virtual ~TreeComponent();
  virtual PrepareLoadBackResult prepare_load_back(RadixNodeId, HybridCacheRequest*) {
    return {};
  }
  virtual void finalize_load_back(HybridCacheRequest*, const PrepareLoadBackResult&, bool) {}
  // Size this component's staging (allocated at hit time).
  virtual PreparePrefetchResult prepare_prefetch(RadixNodeId, std::int64_t /*prefetch_tokens*/) {
    return {};
  }
  // Null: this component needs no staging.
  virtual HostIndices alloc_prefetch_staging(std::int64_t /*num_tokens*/) { return nullptr; }
  virtual std::string host_pool_name() const { return {}; }
  void free_host_values(std::vector<HostIndexTensor> values);

  TreeComponent(const TreeComponent&) = delete;
  TreeComponent& operator=(const TreeComponent&) = delete;

  [[nodiscard]] ComponentType component_type() const noexcept { return component_type_; }

  // DEVICE queries value; HOST/ALL query host_value.
  [[nodiscard]] bool node_has_component_data(const UnifiedTreeNode& node,
                                             EvictLayer target) const;
  [[nodiscard]] bool node_has_component_data(const UnifiedTreeNode& node) const {
    return node_has_component_data(node, EvictLayer::DEVICE);
  }
  [[nodiscard]] std::int64_t value_len(const UnifiedTreeNode& node) const;

  // WALKDOWN refreshes the node, MATCH_END the node and its ancestors with
  // data, INSERT_END nothing.
  virtual void refresh_lru(LRURefreshPhase phase, UnifiedTreeNode& node,
                           UnifiedTreeNode& root_node);

  virtual MatchValidator create_match_validator(bool match_device_only) = 0;

  // Tree-side post-processing inside the match walk.
  virtual void finalize_match_result_in_tree_core(
      TreeMatchResult& result, const MatchPrefixParams& params,
      const std::vector<const IndexTensor*>& value_chunks, std::size_t best_value_len);

  // Cache-level finalize on the RadixNodeId-based result.
  virtual void finalize_match_result_in_cache(const MatchPrefixParams& params,
                                              UnifiedMatchResult& result);

  // Read-only CPU-tier transfer planning.
  virtual std::vector<PoolTransfer> build_hicache_transfers(
      const UnifiedTreeNode& node, CacheTransferPhase phase,
      std::optional<std::int32_t> mamba_pool_idx = {},
      const PrefetchTransferArgs& prefetch = {}) const;
  virtual void commit_hicache_transfer(UnifiedTreeNode& node, CacheTransferPhase phase,
      std::span<const PoolTransfer> transfers, std::vector<CacheAction>& cache_actions,
      const PrefetchCommitArgs& prefetch = {});
  virtual bool needs_incremental_backup(const UnifiedTreeNode& node) const;

  // Returns the index within value_slice from which this component took
  // ownership of the KV slots (prefix_len: none).
  virtual std::int64_t update_component_on_insert_overlap(
      UnifiedTreeNode& node, std::int64_t prefix_len, std::int64_t total_prefix_len,
      std::span<const std::int32_t> value_slice, const InsertParams& params,
      UnifiedInsertResult& result, std::vector<CacheAction>& cache_actions);

  // After unevict_node_on_insert restored the base value. Default no-op.
  virtual void recover_after_unevict(UnifiedTreeNode& node, std::int64_t prefix_len,
                                     std::int64_t total_prefix_len,
                                     const InsertParams& params,
                                     UnifiedInsertResult& result,
                                     std::vector<CacheAction>& cache_actions);

  // Finalize component data on the insert target.
  virtual void commit_insert_component_data(UnifiedTreeNode& node, bool is_new_leaf,
                                            const InsertParams& params,
                                            UnifiedInsertResult& result,
                                            std::vector<CacheAction>& cache_actions);

  // new_parent is the new prefix node.
  virtual void redistribute_on_node_split(UnifiedTreeNode& new_parent,
                                          UnifiedTreeNode& child) = 0;

  // Frees this component's data on `node` into device_frees; returns
  // (device_freed, host_freed).
  virtual std::pair<std::int64_t, std::int64_t> evict_component(
      UnifiedTreeNode& node, ComponentFrees& device_frees, HostComponentFrees& host_frees, EvictLayer target) = 0;

  virtual void drive_host_eviction(std::int64_t num_tokens, Tracker& tracker,
      ComponentFrees& device_frees, HostComponentFrees& host_frees);

  // Higher is evicted later; lower-or-equal priorities on the same node
  // cascade.
  [[nodiscard]] virtual int eviction_priority(bool is_leaf) const;

  // One device-eviction walk.
  void evict_device_start(std::int64_t request_cnt);
  DeviceEvictionStep evict_device_next_node(Tracker& tracker,
                                                    ComponentFrees& device_frees, HostComponentFrees& host_frees);
  void evict_device_end();
  [[nodiscard]] bool is_evict_device_ongoing() const { return is_evict_device_ongoing_; }
  virtual void set_device_eviction_cursor(UnifiedTreeNode*) {
    throw std::logic_error("component has no internal eviction cursor");
  }

  // Component acquire/release hooks select the device or host receipt.
  virtual void acquire_component_lock(UnifiedTreeNode& node, IncLockRefResult& result,
                                      bool lock_host = false) = 0;
  virtual void release_component_lock(UnifiedTreeNode& node,
                                      const DecLockRefParams& params, bool lock_host = false) = 0;
  // Called by the tree core's dec_swa_lock_only on the SWA component; only SWA
  // overrides it, the default throws.
  virtual void release_window_lock(UnifiedTreeNode& node,
                                   std::optional<std::int64_t> swa_uuid_for_lock,
                                   ComponentFrees& device_frees);

  // Apply a component-routed cache action.
  virtual void apply_component_action(const CacheAction& action);

  // Populated by the UnifiedTreeCore constructor.
  UnifiedTreeCore* tree_core = nullptr;

 protected:
  static IndexTensor copy_device_indices(std::span<const std::int64_t> indices);
  virtual void evict_device_start_impl(std::int64_t request_cnt) = 0;
  virtual DeviceEvictionStep evict_device_next_node_impl(
      Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees) = 0;
  virtual void evict_device_end_impl() = 0;

  UnifiedRadixCache& cache_;

 private:
  ComponentType component_type_;
  bool is_evict_device_ongoing_ = false;
};

}  // namespace qvac_grid::unified_cache
