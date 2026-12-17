#pragma once

// The radix tree mechanism (UnifiedTreeNode, UnifiedLRUList,
// UnifiedTreeCore) and its step result types. There is no abstract tree core
// interface (one backend, this one).
//
// The tree owns the nodes, the per-component LRU lists, the per-component
// evictable / protected sizes and the evictable device-leaf set; the cache
// builds the components and passes them in, and the tree drives their hooks.
// The tree never frees anything: it returns freed values (ComponentFrees)
// and emits cache actions (CacheAction) for the cache to execute.
//
// CPU-tier transfer commits and pending acknowledgement state are present.
// Storage page hashes chain per page (cache_salt is not used). Also omitted: KV
// events, sessions, hit counts and node priority (they only feed HiCache and
// non-LRU policies), EAGLE bigram keys, the external cache linker. Eviction is
// LRU.
//
// Keys: at page_size > 1 match and insert keys are floored to whole pages,
// children are keyed by their first page, and every node's key and value
// length is a page multiple.

#include <array>
#include <cstdint>
#include <map>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/base_prefix_cache.h"
#include "qvac_grid/mem_cache/cache_init_params.h"
#include "qvac_grid/mem_cache/unified_cache/cache_action.h"
#include "qvac_grid/mem_cache/unified_cache/component_type.h"
#include "qvac_grid/mem_cache/unified_cache/tree_component.h"

namespace qvac_grid::unified_cache {

// The child key: the first page of tokens (one token at page 1), namespaced by
// the key's extra_key. Children order: keys without an extra_key first, then by
// extra key string, then by tokens.
struct ChildKey {
  bool has_extra = false;
  std::string extra;
  std::vector<std::int64_t> page;
  bool operator<(const ChildKey& other) const;
};

struct UnifiedTreeNode {
  RadixNodeId id = 0;
  // Insertion order of this parent edge (the child order dfs-weight follows).
  RadixNodeId schedule_edge_order = 0;
  UnifiedTreeNode* parent = nullptr;
  // The node's key: its extra_key namespace and tokens.
  bool has_extra = false;
  std::string extra;
  std::vector<std::int64_t> key;
  std::map<ChildKey, UnifiedTreeNode*> children;
  // Indexed by ComponentType.
  std::array<ComponentData, kNumComponentTypes> component_data{};
  std::optional<RadixNodeId> load_back_pending_id;
  std::optional<RadixNodeId> write_through_pending_id;
  bool write_back_queued = false;
  std::int64_t hit_count = 0;
  double last_access_time = 0.0;
  double creation_time = 0.0;
  // One storage page key per key page; the root holds an empty chain, nodes
  // built without storage hold none.
  std::optional<std::vector<std::string>> hash_value;
  // Independent device and host UnifiedLRUList links per component type.
  std::array<UnifiedTreeNode*, 2 * kNumComponentTypes> lru_prev{};
  std::array<UnifiedTreeNode*, 2 * kNumComponentTypes> lru_next{};
  // UnifiedLRUList membership, per pointer slot.
  std::array<bool, 2 * kNumComponentTypes> in_lru{};

  [[nodiscard]] ComponentData& component(ComponentType component_type) noexcept {
    return component_data[index_of(component_type)];
  }
  [[nodiscard]] const ComponentData& component(ComponentType component_type) const noexcept {
    return component_data[index_of(component_type)];
  }
  // evicted: FULL KV not on device (non-root node with no FULL value);
  // backuped is the independent FULL host presence.
  [[nodiscard]] bool backuped() const noexcept {
    return component(BASE_COMPONENT_TYPE).host_value.has_value();
  }
  [[nodiscard]] bool evicted() const noexcept {
    return parent != nullptr && !component(BASE_COMPONENT_TYPE).value.has_value();
  }
  [[nodiscard]] std::optional<std::string> get_last_hash_value() const;
  [[nodiscard]] static std::vector<std::string> get_prefix_hash_values(const UnifiedTreeNode* node);
};

// One doubly linked list per component, threaded through the tree nodes'
// pointer slot for that component, MRU at the head. There is no session
// partition (mid / cursor sentinels).
class UnifiedLRUList {
 public:
  explicit UnifiedLRUList(ComponentType component_type, bool use_host_ptr = false);
  ~UnifiedLRUList();
  UnifiedLRUList(const UnifiedLRUList&) = delete;
  UnifiedLRUList& operator=(const UnifiedLRUList&) = delete;

  void insert_mru(UnifiedTreeNode* node);
  void insert_after(UnifiedTreeNode* previous, UnifiedTreeNode* node);
  void remove_node(UnifiedTreeNode* node);
  void reset_node_mru(UnifiedTreeNode* node);
  // Move node and its ancestors that pass should_include to MRU, keeping
  // their root-ward order behind the node.
  template <typename ShouldInclude>
  void reset_node_and_parents_mru(UnifiedTreeNode* node, const UnifiedTreeNode* root_node,
                                  ShouldInclude&& should_include) {
    UnifiedTreeNode* prev = head_.get();
    while (node != root_node) {
      if (should_include(*node)) {
        require_in_list(node);
        unlink(node);
        add_node_after(prev, node);
        prev = node;
      }
      node = node->parent;
    }
  }
  // As reset_node_and_parents_mru, but stops once the walked keys add up to
  // window_size (the SWA window plus a page).
  template <typename ShouldInclude>
  void reset_node_and_window_ancestors_mru(UnifiedTreeNode* node,
                                           const UnifiedTreeNode* root_node,
                                           std::int64_t window_size,
                                           ShouldInclude&& should_include) {
    UnifiedTreeNode* prev = head_.get();
    std::int64_t accumulated = 0;
    while (node != root_node && accumulated < window_size) {
      if (should_include(*node)) {
        require_in_list(node);
        unlink(node);
        add_node_after(prev, node);
        prev = node;
      }
      accumulated += static_cast<std::int64_t>(node->key.size());
      node = node->parent;
    }
  }
  [[nodiscard]] bool in_list(const UnifiedTreeNode* node) const noexcept {
    return node != nullptr && node->in_lru[pt_];
  }
  // The nearest node toward the head whose lock_ref for this component is 0,
  // or nullptr at the head.
  [[nodiscard]] UnifiedTreeNode* get_prev_no_lock(UnifiedTreeNode* node,
                                                  bool check_id = true) const;
  [[nodiscard]] UnifiedTreeNode* get_lru_no_lock() const;
  [[nodiscard]] UnifiedTreeNode* get_prev_no_host_lock(
      UnifiedTreeNode* node, bool check_id = true) const;
  [[nodiscard]] UnifiedTreeNode* get_lru_no_host_lock() const;
  // The list from MRU to LRU (introspection).
  [[nodiscard]] std::vector<RadixNodeId> mru_order() const;

 private:
  void add_node_after(UnifiedTreeNode* prev_node, UnifiedTreeNode* new_node);
  void unlink(UnifiedTreeNode* node);
  void require_in_list(const UnifiedTreeNode* node) const;

  ComponentType component_type_;
  std::size_t pt_;  // pointer slot: host links follow device links
  std::unique_ptr<UnifiedTreeNode> head_;
  std::unique_ptr<UnifiedTreeNode> tail_;
};

// WALK (one node per step) -> COMMIT (leaf + commit hooks) -> TAIL (refresh).
enum class InsertPhase : std::uint8_t { WALK, COMMIT, TAIL };

// The in-flight resumable insert. The remaining key and value are params.key /
// params.value from total_prefix_length on (params holds the page-aligned key
// and value).
struct InsertWalkState {
  InsertPhase phase = InsertPhase::WALK;
  UnifiedTreeNode* node = nullptr;
  InsertParams params;
  UnifiedInsertResult result;
  std::size_t total_prefix_length = 0;
  bool is_new_leaf = false;
  UnifiedTreeNode* target_node = nullptr;
  std::optional<RadixNodeId> backup_chain_tail;
  // Emitted actions awaiting the next barrier flush (or the final step).
  std::vector<CacheAction> pending_actions;
};

// A barrier's actions, plus the result once the insert completed.
struct InsertStepResult {
  std::vector<CacheAction> actions;
  std::optional<UnifiedInsertResult> result;
};

// Independent allocator units for each tier.
struct BaseEvictionResult {
  ComponentFrees device_frees;
  HostComponentFrees host_frees;
  Tracker tracker{};
};
struct EvictDeviceNextNodeResult : BaseEvictionResult {
  std::optional<RadixNodeId> node_id;
  std::optional<RadixNodeId> mamba_backup_node_id, swa_backup_node_id;
  std::int64_t swa_backup_num_tokens = 0;
  bool made_progress = false;
};
struct EvictDeviceLeafResult : BaseEvictionResult {
  std::optional<BackupKV> backup_kv;
};
struct DropSubtreeNoHostResult : BaseEvictionResult { bool is_dropped = false; };
using DemoteResult = BaseEvictionResult;
using DriveHostEvictionResult = BaseEvictionResult;

// Device frees only (no host frees).
struct DecSwaLockOnlyResult {
  ComponentFrees device_frees;
};

// A node's host->storage backup.
struct StorageBackupSpec {
  HostIndices host_value;
  std::vector<std::int64_t> token_ids;
  std::vector<std::string> hash_value;
  std::optional<std::vector<std::string>> prefix_keys;
  ComponentTransfers comp_xfers;
};

class UnifiedTreeCore {
 public:
  // The components, in registry order (FULL first); the cache owns them.
  UnifiedTreeCore(const CacheInitParams& params, std::vector<TreeComponent*> components);
  ~UnifiedTreeCore();
  UnifiedTreeCore(const UnifiedTreeCore&) = delete;
  UnifiedTreeCore& operator=(const UnifiedTreeCore&) = delete;

  // Rebuild the root, LRUs, sizes and leaf set.
  // The old tree is dropped without freeing its values.
  void reset();

  // Throws std::out_of_range for unknown ids.
  [[nodiscard]] UnifiedTreeNode* node_by_id(RadixNodeId node_id) const;
  // nullptr for unknown ids.
  [[nodiscard]] UnifiedTreeNode* find_node(RadixNodeId node_id) const noexcept;

  // ---- locks ----
  IncLockRefResult inc_lock_ref(RadixNodeId node_id,
                                const std::vector<ComponentType>& skip_lock_components = {});
  DecLockRefResult dec_lock_ref(RadixNodeId node_id, const DecLockRefParams& params,
                                bool skip_swa = false);
  // Release the SWA window lock of the receipt (and the co-located locks of
  // components below SWA's eviction priority, unless the receipt skipped them);
  // a no-op without an SWA component. The window release may free the SWA slots
  // of unlocked device leaves.
  DecSwaLockOnlyResult dec_swa_lock_only(RadixNodeId node_id, const DecLockRefParams& params);

  IncLockRefResult inc_host_lock_ref(RadixNodeId node_id);
  DecLockRefResult dec_host_lock_ref(RadixNodeId node_id, const DecLockRefParams& params);

  // ---- match ----
  UnifiedMatchResult match_prefix(const MatchPrefixParams& params);

  // Collect an already-owned path without matching or refreshing its LRU.
  [[nodiscard]] std::vector<std::int32_t> collect_full_device_indices(
      RadixNodeId from_node, RadixNodeId until_node) const;

  // ---- insert ----
  InsertStepResult begin_insert(const InsertParams& params);
  InsertStepResult resume_insert();
  [[nodiscard]] bool has_ongoing_insert() const noexcept {
    return ongoing_insert_walk_state_.has_value();
  }
  std::vector<CacheAction> end_insert();

  // ---- eviction ----
  void evict_device_start(ComponentType component_type, std::int64_t request_cnt);
  EvictDeviceNextNodeResult evict_device_next_node(ComponentType component_type,
                                                   const Tracker& tracker);
  void evict_device_end(ComponentType component_type);
  EvictDeviceLeafResult evict_device_leaf(RadixNodeId node_id, bool write_back = false);
  std::int64_t mark_write_back_queued(RadixNodeId node_id,
      std::span<const RadixNodeId> copied = {});
  EvictDeviceNextNodeResult finish_internal_component_eviction(ComponentType ct, RadixNodeId node_id);
  DropSubtreeNoHostResult drop_subtree_no_host(RadixNodeId node_id);

  DemoteResult demote(RadixNodeId node_id);
  DriveHostEvictionResult drive_host_eviction(ComponentType component_type, std::int64_t num_tokens);
  void evict_host_leaf(UnifiedTreeNode* node, Tracker& tracker,
      ComponentFrees& device_frees, HostComponentFrees& host_frees);
  [[nodiscard]] bool is_device_walk_candidate(const UnifiedTreeNode* node) const;
  std::uint64_t write_back_duplicate_reclaim_digest = 0;

  // ---- primitives the components call ----
  // A float64 time counter, one per tree.
  double get_and_increase_time_counter() noexcept {
    const double value = time_counter_;
    time_counter_ += 1.0;
    return value;
  }
  std::int64_t next_component_uuid() noexcept { return ++component_uuid_counter_; }
  // Returns the new prefix node.
  UnifiedTreeNode* split_node(UnifiedTreeNode* child, std::size_t split_len,
                              std::vector<CacheAction>* actions = nullptr);
  // Updates the evictable leaf sets (device and host).
  void update_evictable_leaf_sets(UnifiedTreeNode* node);
  [[nodiscard]] bool is_device_leaf(const UnifiedTreeNode* node) const;
  [[nodiscard]] bool is_host_leaf(const UnifiedTreeNode* node) const;
  std::pair<std::int64_t, std::int64_t> evict_component_and_detach_lru(
      UnifiedTreeNode* node, TreeComponent& comp, ComponentFrees& device_frees, HostComponentFrees& host_frees,
      EvictLayer target, Tracker* tracker);
  void cascade_evict(UnifiedTreeNode* node, TreeComponent& trigger, Tracker& tracker,
                     ComponentFrees& device_frees, HostComponentFrees& host_frees, EvictLayer target = EvictLayer::DEVICE);
  void set_component_device_value(RadixNodeId node_id, ComponentType component_type,
                                  IndexTensor value);
  [[nodiscard]] const std::optional<IndexTensor>& get_component_device_value(
      RadixNodeId node_id, ComponentType component_type) const;

  // ---- sizes ----
  [[nodiscard]] std::int64_t component_evictable_size(ComponentType component_type) const noexcept {
    return component_evictable_size_[index_of(component_type)];
  }
  [[nodiscard]] std::int64_t component_protected_size(ComponentType component_type) const noexcept {
    return component_protected_size_[index_of(component_type)];
  }
  // (base value tokens, auxiliary value lengths summed over the components)
  [[nodiscard]] std::pair<std::int64_t, std::int64_t> total_size() const;
  // Whether any registered component holds a device lock on the node.
  [[nodiscard]] bool any_component_locked(const UnifiedTreeNode& node) const noexcept {
    for (const ComponentType ct : component_types_) {
      if (node.component(ct).lock_ref > 0) return true;
    }
    return false;
  }

  // ---- structure ----
  [[nodiscard]] const std::vector<ComponentType>& component_types() const noexcept {
    return component_types_;
  }
  [[nodiscard]] const std::vector<TreeComponent*>& components() const noexcept {
    return components_;
  }
  [[nodiscard]] TreeComponent* component(ComponentType component_type) const noexcept {
    return components_by_type_[index_of(component_type)];
  }
  [[nodiscard]] UnifiedLRUList& lru_list(ComponentType component_type) const {
    return *lru_lists_[index_of(component_type)];
  }
  [[nodiscard]] UnifiedLRUList& host_lru_list(ComponentType ct) const {
    return *host_lru_lists_[index_of(ct)];
  }
  [[nodiscard]] std::size_t node_count() const noexcept { return node_arena_.size(); }
  template <typename F>
  void for_each_node(F&& visit) const {
    for (const auto& [_, node] : node_arena_) visit(*node);
  }

  // Attributes the components read and update.
  const std::int64_t page_size;
  UnifiedTreeNode* root_node = nullptr;
  std::array<std::int64_t, kNumComponentTypes> component_evictable_size_{};
  std::array<std::int64_t, kNumComponentTypes> component_protected_size_{};
  // Node ids of the evictable device leaves.
  // A node removed during an eviction walk stays allocated until the walk
  // ends, so walk state may keep node pointers (see retired_nodes_).
  std::unordered_set<RadixNodeId> evictable_device_leaves;
  std::unordered_set<RadixNodeId> evictable_host_leaves;
  std::int64_t write_through_threshold = 256;
  bool is_write_back = false;
  bool enable_hicache = false;
  // New nodes hash their pages (the external linker is not implemented).
  bool enable_storage = false;
  bool has_swa_host_pool = false;
  bool is_host_memory_buffer_only = false;
  // Storage page keys of a node.
  [[nodiscard]] std::optional<std::string> get_last_hash_value(RadixNodeId node_id) const;
  [[nodiscard]] std::vector<std::string> get_prefix_hash_values(RadixNodeId node_id) const;
  [[nodiscard]] std::vector<std::string> get_hash_values(RadixNodeId node_id) const;
  // Hash every node built while storage was off, parents first.
  std::int64_t backfill_missing_hash_values();
  // Insertion policy, separate from controller submission and allocation.
  bool inc_hit_count_and_check(UnifiedTreeNode& node);
  [[nodiscard]] bool should_backup_after_insert(InsertWalkState& state);
  [[nodiscard]] BackupKV build_backup_kv_action(RadixNodeId node_id,
      bool write_back = false, std::optional<RadixNodeId> stop_at = {}) const;
  BackupKV insert_backup_action(InsertWalkState& state, UnifiedTreeNode& node);
  [[nodiscard]] bool is_round_write_pending(const UnifiedTreeNode& node) const;
  // No auxiliary host row without its FULL host value and no backed node below
  // an unbacked parent.
  [[nodiscard]] bool is_write_through_compatible() const;
  // Commits allocate no slots: caller descriptors contain controller
  // reservations.
  void commit_hicache_transfers(RadixNodeId node_id, CacheTransferPhase phase,
      const ComponentTransfers& transfers, std::vector<CacheAction>& actions,
      const PrefetchCommitArgs& prefetch = {});
  // One component's plan (the PREFETCH phase plans from the prefetch anchor).
  [[nodiscard]] std::vector<PoolTransfer> build_hicache_transfers(ComponentType ct,
      RadixNodeId node_id, CacheTransferPhase phase, const PrefetchTransferArgs& prefetch = {}) const;
  void commit_backup(RadixNodeId node_id, HostIndices host_indices,
      const ComponentTransfers& transfers);
  std::vector<CacheAction> commit_load_back(RadixNodeId node_id, HostIndices device_indices,
      PoolTransfer& kv_transfer, const ComponentTransfers& transfers);
  void finish_load_back(RadixNodeId anchor_node_id);
  std::vector<RadixNodeId> mark_write_through_pending(std::span<const RadixNodeId> nodes,
      RadixNodeId ack_id);
  void finish_write_through(std::span<const RadixNodeId> nodes, RadixNodeId ack_id);
  void update_duplicate_tracking(UnifiedTreeNode* node);
  [[nodiscard]] bool is_full_host_value_settled(const UnifiedTreeNode& node) const;
  [[nodiscard]] bool is_settled_full_host_duplicate(const UnifiedTreeNode& node) const;
  [[nodiscard]] const std::list<RadixNodeId>& full_host_duplicates() const noexcept {
    return full_host_duplicates_;
  }
  // Specs retain input values; allocation and submission live in the
  // cache/controller.
  [[nodiscard]] std::pair<HostIndices, ComponentTransfers> build_backup_spec(RadixNodeId node_id) const;
  // insert_host: graft a storage-fetched (host-only) path below
  // node_id. Writes no device value; prefix_len is the host prefix already
  // present (write-through) or the matched length (write-back).
  UnifiedInsertResult insert_host(RadixNodeId node_id, std::span<const std::int64_t> key,
                                  bool has_extra, std::string_view extra,
                                  std::span<const std::int64_t> host_value,
                                  std::span<const std::string> hash_value);
  // prefetch_anchor_info: the anchor's namespace (nullopt at the root).
  [[nodiscard]] std::optional<std::string> prefetch_anchor_extra_key(RadixNodeId node_id) const;
  // build_storage_backup_spec; nullopt when the node has no FULL host value.
  [[nodiscard]] std::optional<StorageBackupSpec> build_storage_backup_spec(
      RadixNodeId node_id, bool pass_prefix_keys) const;
  [[nodiscard]] std::pair<PoolTransfer, ComponentTransfers> build_load_back_spec(
      RadixNodeId node_id, std::optional<std::int32_t> mamba_pool_idx = {}) const;

 private:
  UnifiedTreeNode* new_node();
  void unregister_node(UnifiedTreeNode* node);
  // Key helpers.
  [[nodiscard]] ChildKey child_key(const UnifiedTreeNode* node, std::size_t offset = 0) const;
  [[nodiscard]] ChildKey query_child_key(std::string_view extra, bool has_extra,
                                         std::span<const std::int64_t> key,
                                         std::size_t offset) const;
  [[nodiscard]] std::size_t match_len(const std::vector<std::int64_t>& node_key,
                                      std::span<const std::int64_t> key, std::size_t offset,
                                      std::size_t key_len) const;

  void release_components(UnifiedTreeNode* node, const DecLockRefParams& params,
                          bool skip_swa_and_below, bool lock_host = false);
  TreeMatchResult match_prefix_helper(std::span<const std::int64_t> key,
                                      std::string_view extra_key,
                                      std::vector<const IndexTensor*>& value,
                                      std::size_t& best_value_len);
  UnifiedMatchResult match_post_processor(const MatchPrefixParams& params,
                                          const std::vector<const IndexTensor*>& value,
                                          TreeMatchResult result,
                                          std::size_t best_match_device_value_len);
  std::optional<std::pair<UnifiedTreeNode*, std::size_t>> device_prefix_covered_by_match(
      UnifiedTreeNode* best_match_node);
  void touch_node(UnifiedTreeNode* node);
  InsertStepResult advance_insert();
  static bool is_deferrable_action(const CacheAction& action) noexcept;
  void insert_walk_step(InsertWalkState& state);
  void finish_insert_walk_node(InsertWalkState& state, UnifiedTreeNode* node,
                                std::size_t prefix_len);
  void unevict_node_on_insert(UnifiedTreeNode* node,
                              std::span<const std::int32_t> fresh_value);
  void insert_commit_step(InsertWalkState& state);
  void insert_tail_step(InsertWalkState& state);
  UnifiedTreeNode* add_new_node(UnifiedTreeNode* parent, std::span<const std::int64_t> key,
                                std::span<const std::int32_t> value, bool has_extra,
                                std::string_view extra);
  template <typename LruOp>
  void for_each_component_lru(UnifiedTreeNode* node, LruOp&& lru_op, bool skip_existing);
  void release_all_component_layers(UnifiedTreeNode* node, Tracker& tracker,
                                    ComponentFrees& device_frees, HostComponentFrees& host_frees);
  void delete_unbacked_device_leaf(UnifiedTreeNode* node, Tracker& tracker,
                                   ComponentFrees& device_frees, HostComponentFrees& host_frees);
  [[nodiscard]] bool is_cascade_evict_leaf(const UnifiedTreeNode* node, EvictLayer target) const;
  static bool should_cascade_evict_component(const UnifiedTreeNode* node,
                                             const TreeComponent& trigger,
                                             const TreeComponent& comp, EvictLayer target,
                                             bool is_leaf);
  void remove_leaf_from_parent(UnifiedTreeNode* node);
  void iteratively_delete_tombstone_ancestors(UnifiedTreeNode* cur, Tracker& tracker,
                                              ComponentFrees& device_frees, HostComponentFrees& host_frees);

  bool can_reclaim_full_host_duplicate(const UnifiedTreeNode* node) const;
  void reclaim_full_host_duplicates(std::int64_t num_tokens, Tracker& tracker,
      ComponentFrees& device_frees, HostComponentFrees& host_frees);

  std::map<ComponentType, RadixNodeId> pending_internal_evictions_;
  std::int64_t write_back_queued_count_ = 0;

  // Kept in insertion order; membership is rechecked by reclamation.
  std::list<RadixNodeId> full_host_duplicates_;
  std::unordered_map<RadixNodeId, std::list<RadixNodeId>::iterator> duplicate_positions_;
  std::vector<ComponentType> component_types_;
  std::vector<TreeComponent*> components_;
  std::array<TreeComponent*, kNumComponentTypes> components_by_type_{};
  std::array<std::unique_ptr<UnifiedLRUList>, kNumComponentTypes> lru_lists_{};
  std::array<std::unique_ptr<UnifiedLRUList>, kNumComponentTypes> host_lru_lists_{};
  std::unordered_map<RadixNodeId, std::unique_ptr<UnifiedTreeNode>> node_arena_;
  // Nodes removed from the tree, kept allocated until the device-eviction
  // walk ends (evict_device_end) or the tree resets: a component's walk
  // state may still point at them.
  std::vector<std::unique_ptr<UnifiedTreeNode>> retired_nodes_;
  std::optional<InsertWalkState> ongoing_insert_walk_state_;
  double time_counter_ = 1.0;
  std::int64_t component_uuid_counter_ = 1;
  RadixNodeId next_node_id_ = 1;
};

}  // namespace qvac_grid::unified_cache
