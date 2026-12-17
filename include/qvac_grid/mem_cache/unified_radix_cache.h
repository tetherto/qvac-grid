#pragma once

// UnifiedRadixCache component architecture:
//   unified_radix_cache.h                       UnifiedRadixCache: the
//       controller; drives match / insert / evict / locks through the tree
//       core and executes the actions and frees it returns
//   unified_cache/unified_tree_core.h           UnifiedTreeCore (tree, LRUs,
//       sizes, leaf set), UnifiedTreeNode, UnifiedLRUList
//   unified_cache/tree_component.h              TreeComponent hooks
//   unified_cache/full_component.h              FullComponent
//   unified_cache/swa_component.h               SWAComponent
//   unified_cache/mamba_component.h             MambaComponent
//   unified_cache/cache_action.h                CacheAction
// under include/qvac_grid/mem_cache/, with sources under src/mem_cache/.
//
// The cache builds the components CacheInitParams::tree_components names,
// FULL first, then SWA (hybrid sliding-window models, e.g. FULL + SWA) and /
// or MAMBA (hybrid linear-attention models, e.g. FULL + MAMBA). Any
// page_size, LRU eviction, the HiCache host tier and storage; no sessions /
// external linker / DCP / EAGLE bigram keys;
// mamba_max_states_per_path is unlimited or a positive soft cap.
//
// Values are opaque: FULL values are int32 KV slot indices (one per token),
// SWA values the matching SWA pool slots, MAMBA values one int32 state slot
// per node. The controller allocates host/load-back slots; the cache hands
// slots it releases back through its AllocatorPort, in a deterministic order,
// and reads the allocators' available sizes (and, with SWA, the full-to-SWA
// mapping) from it.
//
// The driver API: match_prefix, insert, evict(EvictParams),
// evict_for_alloc(KVDemand), inc_lock_ref returning the lock receipt
// (IncLockRefResult), dec_lock_ref replaying it (DecLockRefParams) and
// dec_swa_lock_only releasing its SWA window early.
//
// At page_size > 1: match and insert keys are floored to whole pages (a
// partial tail page is never cached), children are keyed by their first page,
// and every node's key and value length is a page multiple.

#include <array>
#include <chrono>
#include <cstdint>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/base_prefix_cache.h"
#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/managers/cache_controller_storage.h"
#include "qvac_grid/mem_cache/cache_init_params.h"
#include "qvac_grid/mem_cache/storage_prefetch.h"
#include "qvac_grid/mem_cache/unified_cache/cache_action.h"
#include "qvac_grid/mem_cache/unified_cache/component_type.h"
#include "qvac_grid/mem_cache/unified_cache/tree_component.h"

namespace qvac_grid {

class SWATokenToKVPoolAllocator;

namespace unified_cache {
class UnifiedTreeCore;
class StorageAttachment;
}

// Read-only view of one node, for tests and differential traces.
struct UnifiedRadixNodeView {
  RadixNodeId id = 0;
  std::optional<RadixNodeId> parent;
  std::optional<std::string> extra_key;
  std::vector<std::int64_t> key;
  std::optional<std::vector<std::int32_t>> full_value;
  std::optional<std::vector<std::int32_t>> swa_value;
  std::optional<std::int32_t> mamba_value;
  std::int64_t full_lock_ref = 0;
  std::int64_t swa_lock_ref = 0;
  std::int64_t mamba_lock_ref = 0;
  // The SWA window-lock boundary stamp.
  std::optional<std::int64_t> swa_uuid;
  double last_access_time = 0.0;
  bool evictable_leaf = false;
  // Children in (namespace, first page) order: no-extra-key children first,
  // then by extra key string, then by the first page's tokens.
  std::vector<RadixNodeId> children;
};

class UnifiedRadixCache final : public BasePrefixCache {
 public:
  // The allocator side of the cache: the KV allocator and the recurrent-state
  // allocator, reduced to the entry points the cache and its components call.
  // The frees are required whenever the cache can free; a size reader only
  // when evict_for_alloc needs it.
  struct AllocatorPort {
    using Indices = std::vector<std::int32_t>;
    // free_segment(indices, start_pos=0): duplicate (insert) or evicted FULL
    // KV slots (FreeDeviceKV; without SWA, FULL's own frees too), one call
    // per freed range, in walk order. With an SWA allocator this is the
    // SWA-aware combined free.
    std::function<void(const Indices&)> free_kv;
    // Evicted / tombstoned mamba slots, one call per slot.
    std::function<void(std::int32_t)> free_mamba;
    // The KV allocator's available_size().
    std::function<std::int64_t()> available_size;
    // SWATokenToKVPoolAllocator::full_available_size() (its full-attention
    // side) and swa_available_size() (its window side). Empty for a
    // single-pool allocator, which has neither.
    std::function<std::int64_t()> full_available_size;
    std::function<std::int64_t()> swa_available_size;
    // The allocator's window pools, by the names a KVDemand uses for them;
    // empty for a single-pool allocator.
    std::vector<std::string> window_pool_names;
    // The recurrent-state allocator's free slots.
    std::function<std::int64_t()> mamba_available_size;

    // A window pool sits beside the token pool.
    [[nodiscard]] bool has_window_pool() const noexcept { return !window_pool_names.empty(); }
    // What the token pool can serve now: the full-attention side of an
    // allocator that keeps a window pool, available_size() otherwise. Throws
    // std::logic_error when the reader is not bound.
    [[nodiscard]] std::int64_t owner_available_size() const;
    // Evict unlocked prefix-cache entries until the allocator can serve
    // num_tokens. A single pool that falls short asks evict_for_alloc for
    // KVDemand{.full_tokens = num_tokens}; with a window pool
    // (has_window_pool()), either side falling short asks for
    // KVDemand::same_tokens over the window pools. Nothing without a
    // prefix-sharing cache.
    void evict_to_free_tokens(UnifiedRadixCache* tree_cache, std::int64_t num_tokens) const;

    // The SWA allocator's side, required by the SWA component
    // (SWATokenToKVPoolAllocator; swa_allocator_port binds all of it):
    // free_full_segment(indices, 0): FreeDeviceKVFullOnly and a locked-full
    // recovery's incoming full slots (their SWA peers already released).
    std::function<void(const Indices&)> free_full_kv;
    // full_attn_allocator.free_segment(indices, 0): FULL's own frees with an
    // SWA component (the SWA side goes through SWA's frees).
    std::function<void(const Indices&)> free_full_attn_kv;
    // free_swa_segment(full_indices, 0): SWA's frees, by full indices.
    std::function<void(const Indices&)> free_swa_kv;
    // translate_loc_from_full_to_swa, set_full_to_swa_mapping,
    // clear_full_to_swa_mapping.
    std::function<Indices(const Indices&)> translate_full_to_swa;
    std::function<void(const Indices& full, const Indices& swa)> set_full_to_swa_mapping;
    std::function<void(const Indices& full)> clear_full_to_swa_mapping;
    // Takes one slot from the existing state pool.
    std::function<std::optional<std::int32_t>()> take_mamba;
  };

  // The KV side of the port bound to an SWATokenToKVPoolAllocator, its
  // window_pool_names included (the mamba entries stay unbound). The
  // allocator must outlive the cache.
  [[nodiscard]] static AllocatorPort swa_allocator_port(SWATokenToKVPoolAllocator& allocator);

  // Builds params.tree_components (FULL first; SWA needs sliding_window_size
  // and an SWA-bound port, MAMBA mamba_cache_chunk_size), then the tree core.
  // The checkpoint grid of MAMBA is lcm(mamba_cache_chunk_size, page_size).
  UnifiedRadixCache(AllocatorPort allocator, const CacheInitParams& params);
  ~UnifiedRadixCache();

  UnifiedRadixCache(const UnifiedRadixCache&) = delete;
  UnifiedRadixCache& operator=(const UnifiedRadixCache&) = delete;
  UnifiedRadixCache(UnifiedRadixCache&&) = delete;
  UnifiedRadixCache& operator=(UnifiedRadixCache&&) = delete;

  // The match never copies a recurrent state (the COW slot allocation is the
  // caller's job). May split a node on a partial edge. An empty extra_key
  // means no namespace.
  UnifiedMatchResult match_prefix(const MatchPrefixParams& params) override {
    return match_prefix(std::vector<std::int64_t>(params.key.begin(), params.key.end()),
                        params.extra_key);
  }
  UnifiedMatchResult match_prefix(const std::vector<std::int64_t>& key,
                                  std::string_view extra_key = {});

  [[nodiscard]] std::vector<std::size_t> dfs_weight_order(const std::vector<RadixNodeId>& nodes) const;

  [[nodiscard]] std::vector<std::int32_t> path_device_indices(RadixNodeId node) const;

  // The key is floored to whole pages and the value truncated to it;
  // value.size() must cover the floored key; key and value must outlive the
  // call. Duplicate slots value[max(prev_prefix_len, off) : off + overlap] of
  // every overlapped node are released after the walk (the part below
  // swa_evicted_seqlen full-only). With MAMBA, a key that is non-empty after
  // flooring requires mamba_value (rejected before anything is mutated).
  UnifiedInsertResult insert(const InsertParams& params) override;
  // insert() with the FULL + MAMBA fields.
  UnifiedInsertResult insert(const std::vector<std::int64_t>& key,
                             const std::vector<std::int32_t>& value,
                             std::optional<std::int32_t> mamba_value,
                             std::int64_t prev_prefix_len,
                             std::string_view extra_key = {});

  // Each component in component order (FULL first) acquires its lock on
  // `node` unless skip_lock_components names it (FULL: the path node..root;
  // MAMBA: the node alone). Returns the receipt the paired dec_lock_ref must
  // replay.
  IncLockRefResult inc_lock_ref(
      RadixNodeId node,
      const std::vector<unified_cache::ComponentType>& skip_lock_components = {}) override;
  // Releases what the receipt acquired, auxiliaries first (reverse component
  // order). params.node_id, if set, must be `node`. skip_swa: the SWA part
  // (and the components with a lower eviction priority than SWA) was already
  // released early (dec_swa_lock_only); without an SWA component it changes
  // nothing.
  DecLockRefResult dec_lock_ref(RadixNodeId node, const DecLockRefParams& params,
                                bool skip_swa = false) override;

  TreeLock lock(RadixNodeId node,
                const std::vector<unified_cache::ComponentType>& skip_lock_components = {});
  void unlock(const std::optional<TreeLock>& lock);
  void release_swa(std::optional<TreeLock>& lock);

  // Each registered component in component order (FULL first) walks until
  // this call evicted its requested count, cascades included; a component an
  // earlier cascade already covered is skipped. Leaf eviction is
  // node-granular and may overshoot. A request for a component the cache does
  // not have (SWA in a FULL + MAMBA cache) is ignored.
  EvictResult evict(const EvictParams& params) override;
  // Evict so that an allocation of `demand` (what it will take, not what to
  // evict) can be served. Every allocator the port binds keeps pools of its
  // own, so this is evict_pool_shortfalls. Nothing when the cache is
  // disabled.
  EvictResult evict_for_alloc(const KVDemand& demand) override;
  // Per tree component, the demand's count (demand_by_type: an absent
  // window, or the state slots of a cache without MAMBA, take nothing; a
  // window the cache keeps no slot for throws std::out_of_range) less what
  // its pool can serve now (pool_available). Components that are short
  // evict their shortfall, each walk stopping once its pool can serve its
  // demand (a FULL leaf cascade can free a window's or a state's entries
  // too). Nothing is evicted, and no write-back drain runs, when no pool is
  // short.
  EvictResult evict_pool_shortfalls(const KVDemand& demand);
  [[nodiscard]] std::vector<std::string> window_pool_names() const {
    return supports_swa() ? std::vector<std::string>{"swa"} : std::vector<std::string>{};
  }
  // The tree slot keeping window sub-pool `sub_pool`; std::out_of_range
  // when none does.
  [[nodiscard]] unified_cache::ComponentType window_slot_of(std::string_view sub_pool) const;
  // Release the SWA window of the receipt early (and the co-located locks of
  // components below SWA's eviction priority, unless the receipt skipped
  // them), freeing the SWA slots of device leaves left unlocked; the full lock
  // stays. A no-op without an SWA component. The paired release then passes
  // skip_swa.
  void dec_swa_lock_only(RadixNodeId node, const DecLockRefParams& params);

  [[nodiscard]] bool supports_swa() const noexcept override;
  [[nodiscard]] bool supports_mamba() const noexcept override;
  [[nodiscard]] bool supports_prefix_sharing() const noexcept override { return !disable_; }
  // The history the tree retains for its window: the SWA component's
  // sliding_window_size; nullopt without SWA.
  [[nodiscard]] std::optional<std::int64_t> sliding_window_size() const noexcept;

  [[nodiscard]] std::int64_t full_evictable_size() const override;
  [[nodiscard]] std::int64_t full_protected_size() const override;
  [[nodiscard]] std::int64_t swa_evictable_size() const;
  [[nodiscard]] std::int64_t swa_protected_size() const;
  [[nodiscard]] std::int64_t mamba_evictable_size() const;
  [[nodiscard]] std::int64_t mamba_protected_size() const;
  // Cached FULL tokens.
  [[nodiscard]] std::int64_t total_size() const override;
  // The auxiliary values summed over the components (MAMBA slots, SWA
  // tokens).
  [[nodiscard]] std::int64_t total_aux_size() const;
  // total_aux_size() of a FULL + MAMBA cache: the cached mamba slots.
  [[nodiscard]] std::int64_t total_mamba_size() const { return total_aux_size(); }

  // Flush: callers reset only when fully idle; UnifiedTreeCore::reset() then
  // drops the tree without freeing values (the allocators are cleared
  // wholesale by the caller). HiCache transfers drain before reset; returns
  // false if request locks remain afterward.
  bool reset() override;

  // Internal assembly boundary; no CLI exposure until serving qualification.
  // init_hicache: attach before requests; cache owns controller/pool
  // lifetime.
  struct HiCacheEventSync {
    int tp_world_size = 1;
    int pp_size = 1;
    int pp_rank = 0;
    // Attention-group MIN on PP0, then a sync across pipeline stages.
    // In-place signed int64 values preserve [digest, -digest]. The owner
    // binds the existing CPU groups, and must outlive this cache.
    std::function<void(std::span<std::int64_t>)> all_reduce;
    // Advance/drain the PP send window once per tick.
    std::function<void()> bound_async_work;
  };
  // Startup CPU-group binding may precede host/controller assembly. No
  // collective runs without an attached controller.
  void set_hicache_event_sync(HiCacheEventSync sync);
  void init_hicache(std::unique_ptr<HiCacheControllerInterface> controller,
                    const std::string& write_policy);
  void init_hicache(std::unique_ptr<HiCacheControllerInterface> controller,
                    const std::string& write_policy, HiCacheEventSync sync);
  // Assembly has already installed the group entry. Derived payloads share
  // the source allocation; they are not tree components.
  void register_sidecar_pool(SidecarPoolSpec spec);
  [[nodiscard]] std::vector<PoolTransfer> build_sidecar_transfers(
      unified_cache::CacheTransferPhase phase, const PoolTransfer& kv,
      const unified_cache::ComponentTransfers& components) const;
  [[nodiscard]] const std::shared_ptr<HostPoolGroup>& host_pool_group() const {
    return host_pool_group_;
  }
  std::int64_t evict_host(std::int64_t num_tokens,
      unified_cache::ComponentType component = unified_cache::BASE_COMPONENT_TYPE);
  // Frees through the storage workers' release queues (drained in
  // rank-agreed counts).
  void append_host_mem_release(HostIndices host_indices,
                               std::span<const PoolTransfer> extra_pools = {});
  void flush_pending_backups();
  bool backup_node_for_write_back(RadixNodeId node);
  // Explicit counts are already rank-agreed; absent counts poll and reduce even
  // if this rank has no outstanding receipt, so every rank joins the
  // collective.
  void writing_check(bool write_back = false, std::optional<std::size_t> finish_count = {});
  void loading_check(std::optional<std::size_t> finish_count = {});
  void check_hicache_events();
  // Write/load acks, then (storage on) the hit, prefetch-ack, backup-ack and
  // release queue sizes plus one per extra host pool, all MIN-reduced with
  // the digest check.
  struct HiCacheReadyCounts {
    std::size_t writes = 0, loads = 0;
    std::vector<std::int64_t> storage_queue_sizes;
    std::vector<std::string> extra_pool_names;
  };
  [[nodiscard]] HiCacheReadyCounts sync_hicache_ready_counts();

  // The single storage-enable point. Turning storage on hashes nodes that
  // predate it. Requires the controller's storage half to be attached; trees
  // whose components have no supported storage phases (SWA) are rejected.
  struct StorageRuntimeConfig {
    std::int64_t prefetch_threshold = 256;
    double prefetch_timeout_base = 1.0;
    double prefetch_timeout_per_ki_token = 0.25;
    bool hicache_storage_pass_prefix_keys = false;
    bool enable_storage = false;
    // init_hicache: --hicache-storage-prefetch-policy.
    std::string prefetch_stop_policy = "best_effort";
  };
  void apply_storage_runtime_config(const StorageRuntimeConfig& config);
  [[nodiscard]] bool enable_storage() const noexcept { return enable_storage_; }
  [[nodiscard]] const StorageRuntimeConfig& storage_runtime_config() const noexcept {
    return storage_runtime_config_;
  }

  // ---- Storage backend lifecycle (delegated to StorageAttachment)
  // ---- The caller (the scheduler) guarantees no running or queued request.
  // Returns (success, message); an admin operation never throws.
  std::pair<bool, std::string> attach_storage_backend(
      const std::string& storage_backend, const std::optional<std::string>& extra_config_json,
      const std::optional<std::string>& served_model_name,
      const std::optional<std::string>& prefetch_policy,
      const std::optional<std::string>& write_policy);
  std::pair<bool, std::string> detach_storage_backend();
  // Best-effort detach at process exit.
  void shutdown_storage_backend();
  bool clear_storage_backend();
  // No cross-rank synchronization.
  void drain_storage_control_queues_local();
  // The attached backend's class name, empty without a storage backend.
  [[nodiscard]] std::string storage_backend_type() const;
  // Queue a backed node's host pages for storage under a host lock released
  // by the backup acknowledgement.
  void write_backup_storage(RadixNodeId node_id);

  // ---- L3 -> L2 storage prefetch (cache host-memory mode) ----
  // prefetch_from_storage: query storage for new_input_tokens below the last
  // host node and, on a hit, fetch it into host memory. The span starts at
  // matched_prefix_len (device + host match). Returns the PP ticket decision
  // (always nullopt here: no PP tickets).
  std::optional<bool> prefetch_from_storage(const CacheRequestHandle& request,
      RadixNodeId last_host_node_id, std::vector<std::int64_t> new_input_tokens,
      std::optional<std::string> last_hash, std::optional<std::vector<std::string>> prefix_keys,
      std::int64_t matched_prefix_len, std::optional<std::string> extra_key,
      std::optional<std::int64_t> storage_hit_end = {});
  // False while the request must keep waiting.
  bool check_prefetch_progress(const CacheRequestHandle& request);
  // (L3-loaded tokens, absolute start).
  std::pair<std::int64_t, std::optional<std::int64_t>> pop_prefetch_loaded_span(
      const CacheRequestHandle& request);
  // Cache mode: closes the wait budget.
  void finish_storage_prefetch_admission(const CacheRequestHandle& request);
  void abandon_attempt(const CacheRequestHandle& request);
  [[nodiscard]] bool has_ongoing_prefetch(const CacheRequestHandle& request) const {
    return ongoing_prefetch_index_.contains(request);
  }
  [[nodiscard]] std::size_t ongoing_prefetch_count() const noexcept {
    return ongoing_prefetch_.size();
  }
  [[nodiscard]] bool can_poll_prefetch_progress() const {
    return enable_storage_ && storage_runtime_config_.prefetch_stop_policy == "wait_complete";
  }
  [[nodiscard]] StoragePrefetchRetries& storage_prefetch_retries() noexcept {
    return storage_prefetch_retries_;
  }
  [[nodiscard]] bool hicache_storage_pass_prefix_keys() const noexcept {
    return storage_runtime_config_.hicache_storage_pass_prefix_keys;
  }
  // Tree queries the scheduler's storage prefetch reads.
  [[nodiscard]] bool is_backuped(RadixNodeId node) const;
  [[nodiscard]] std::optional<std::string> get_last_hash_value(RadixNodeId node) const;
  [[nodiscard]] std::vector<std::string> get_prefix_hash_values(RadixNodeId node) const;
  [[nodiscard]] std::size_t ongoing_backup_count() const noexcept { return ongoing_backup_.size(); }
  bool load_back(RadixNodeId node, std::optional<std::int64_t> mem_quota = {},
                 HybridCacheRequest* req = nullptr);
  std::optional<std::pair<std::int64_t, RadixNodeId>> init_load_back(
      const InitLoadBackParams& params);
  [[nodiscard]] std::vector<std::int32_t> collect_full_device_indices(
      RadixNodeId node, RadixNodeId ancestor) const;
  [[nodiscard]] bool transfers_in_flight() const;
  int ready_to_load_host_cache();
  [[nodiscard]] bool is_load_back_event_done(int consumer_index) const;
  [[nodiscard]] bool has_free_load_back_slot() const;
  [[nodiscard]] LayerDoneCounter* layer_done_counter() const;
  // Null until init_hicache.
  [[nodiscard]] HiCacheControllerInterface* cache_controller() const noexcept {
    return cache_controller_.get();
  }

  // ---- introspection ----
  [[nodiscard]] RadixNodeId root_id() const;
  [[nodiscard]] bool contains(RadixNodeId node) const;
  [[nodiscard]] UnifiedRadixNodeView node_view(RadixNodeId node) const;
  // A component's device LRU from MRU to LRU (empty for FULL, which uses
  // the leaf set, and for an unregistered component).
  [[nodiscard]] std::vector<RadixNodeId> lru_order(unified_cache::ComponentType component) const;
  [[nodiscard]] std::vector<RadixNodeId> mamba_lru_order() const {
    return lru_order(unified_cache::ComponentType::MAMBA);
  }
  [[nodiscard]] std::size_t node_count() const;
  [[nodiscard]] std::int64_t page_size() const noexcept { return page_size_; }
  // lcm(mamba_cache_chunk_size, page_size); 0 without MAMBA.
  [[nodiscard]] std::int64_t checkpoint_grid() const noexcept { return checkpoint_grid_; }

  // The allocator entry points the components free through
  // (FullComponent / SWAComponent / MambaComponent::apply_component_action).
  [[nodiscard]] const AllocatorPort& allocator_port() const noexcept { return allocator_; }

 private:
  bool load_back_transfers(RadixNodeId node, std::optional<std::int64_t> quota,
      std::optional<std::int32_t> mamba_pool_idx, const IncLockRefResult& locked,
      const DecLockRefParams& ancestor_lock, const DecLockRefParams& host_lock);
  using ComponentType = unified_cache::ComponentType;
  // Per component, what its pool must be able to serve;
  // nullopt for a component without a demand.
  using DemandByType =
      std::array<std::optional<std::int64_t>, unified_cache::kNumComponentTypes>;

  UnifiedMatchResult match_prefix_in_tree(const std::vector<std::int64_t>& key,
                                          std::string_view extra_key);
  void apply_cache_actions(std::vector<unified_cache::CacheAction>& actions);
  void apply_cache_action(const unified_cache::CacheAction& action);
  void free_values(unified_cache::ComponentFrees& device_frees);
  void free_values(unified_cache::ComponentFrees& device_frees,
                   unified_cache::HostComponentFrees& host_frees);
  // What the component's own pool can serve now. FULL: the allocator's
  // owner_available_size(); SWA: swa_available_size(); MAMBA: the
  // recurrent-state allocator's free slots. std::invalid_argument for a
  // component the cache does not keep; std::logic_error when the port lacks
  // the reader.
  [[nodiscard]] std::int64_t pool_available(ComponentType component_type) const;
  // Per tree component, what an allocation's demand takes of it.
  [[nodiscard]] unified_cache::Tracker demand_by_type(const KVDemand& demand) const;
  // Evict params; with a demand, each component's walk stops once its pool
  // can serve it. A null demand is a plain evict.
  EvictResult evict_with_demand(const EvictParams& params, const DemandByType* demand);
  void evict_components(const unified_cache::Tracker& request_by_type,
                        unified_cache::Tracker& tracker, const DemandByType* demand);
  void drain_host_frees(unified_cache::HostComponentFrees& frees);
  std::int64_t execute_and_commit_kv_backup(const unified_cache::BackupKV& action,
                                           bool write_back = false);
  void finish_write_through_ack(RadixNodeId ack_id);
  static std::size_t count_ready_acks(const std::deque<HiCacheAck>& queue);
  void all_reduce_hicache(std::span<std::int64_t> values) const;
  // total_size() and total_aux_size(), computed once per tree state (see
  // total_size_).
  const std::pair<std::int64_t, std::int64_t>& totals() const;

  // Drops the memoized totals when a mutating method starts and ends (a
  // free callback may read them mid-mutation).
  class TotalsInvalidator {
   public:
    explicit TotalsInvalidator(const UnifiedRadixCache& cache) : cache_(cache) {
      cache_.total_size_.reset();
    }
    ~TotalsInvalidator() { cache_.total_size_.reset(); }
    TotalsInvalidator(const TotalsInvalidator&) = delete;
    TotalsInvalidator& operator=(const TotalsInvalidator&) = delete;

   private:
    const UnifiedRadixCache& cache_;
  };

  struct OngoingWriteThrough {
    RadixNodeId node;
    std::optional<DecLockRefParams> lock;
    std::vector<RadixNodeId> publish_nodes;
  };
  struct OngoingLoadBack {
    RadixNodeId node;
    DecLockRefParams device_lock, host_lock;
  };
  std::shared_ptr<HostPoolGroup> host_pool_group_;
  std::vector<SidecarPoolSpec> sidecar_pool_specs_;
  std::unique_ptr<HiCacheControllerInterface> cache_controller_;
  HiCacheEventSync hicache_sync_;
  std::map<RadixNodeId, OngoingWriteThrough> ongoing_write_through_;
  std::map<RadixNodeId, std::deque<OngoingLoadBack>> ongoing_load_back_;
  // Backups in flight with their requested tokens, keyed by storage operation
  // id.
  struct OngoingBackup {
    RadixNodeId node;
    DecLockRefParams host_lock;
    std::int64_t requested_tokens;
  };
  std::map<std::int64_t, OngoingBackup> ongoing_backup_;
  friend class unified_cache::StorageAttachment;
  std::unique_ptr<unified_cache::StorageAttachment> storage_attachment_;
  // Applies the write policy.
  void set_write_policy(const std::string& write_policy);
  bool enable_storage_ = false;
  StorageRuntimeConfig storage_runtime_config_;
  CacheControllerStorage& controller_storage() const;
  void raise_if_storage_workers_died() const;
  void drain_storage_control_queues_impl(const std::vector<std::int64_t>& sizes,
                                         const std::vector<std::string>& extra_pool_names,
                                         CacheControllerStorage* storage = nullptr);

  // Kept in insertion order for the deadline vote and the sync digest.
  struct OngoingPrefetch {
    RadixNodeId anchor_node_id = 0;
    std::vector<std::int64_t> prefetch_key;
    std::optional<std::string> extra_key;
    HostIndices host_indices;
    std::shared_ptr<PrefetchOperation> operation;
    DecLockRefParams anchor_lock_params;
    unified_cache::ComponentTransfers comp_xfers;
    // Sidecar transfers follow the component transfers in the operation's
    // pool_transfers; they resolve from their source.
    std::vector<PoolTransfer> sidecar_xfers;
  };
  // The timer starts at the first blocked poll.
  struct StoragePrefetchWait {
    std::optional<std::chrono::steady_clock::time_point> started;
    double timeout_s = 0.0;
    bool expired = false;
  };
  using OngoingPrefetchList = std::list<std::pair<CacheRequestHandle, OngoingPrefetch>>;
  OngoingPrefetchList ongoing_prefetch_;
  std::map<CacheRequestHandle, OngoingPrefetchList::iterator> ongoing_prefetch_index_;
  std::map<CacheRequestHandle, std::int64_t> prefetch_loaded_tokens_by_reqid_;
  std::map<CacheRequestHandle, std::int64_t> prefetch_loaded_storage_start_by_reqid_;
  std::map<CacheRequestHandle, StoragePrefetchWait> storage_prefetch_wait_;
  StoragePrefetchRetries storage_prefetch_retries_;
  OngoingPrefetch* find_prefetch(const CacheRequestHandle& request);
  OngoingPrefetch take_prefetch(const CacheRequestHandle& request);
  [[nodiscard]] double prefetch_timeout_per_page() const;
  void start_storage_prefetch_wait(const PrefetchOperation& operation);
  [[nodiscard]] bool prefetch_deadline_expired(const PrefetchOperation& operation) const;
  void mark_prefetch_deadline_expired(PrefetchOperation& operation);
  [[nodiscard]] bool can_terminate_prefetch(const PrefetchOperation& operation) const;
  void vote_prefetch_deadlines();
  [[nodiscard]] std::uint64_t hicache_sync_digest() const;
  void handle_prefetch_result(const std::shared_ptr<PrefetchOperation>& operation);
  bool check_hybrid_prefetch_result(const CacheRequestHandle& request, PrefetchOperation& operation,
                                    const HostIndices& host_indices);
  void retire_ongoing_prefetch(const CacheRequestHandle& request, HostIndices host_indices,
                               const std::vector<PoolTransfer>* extra_pools);
  void revoke_pending_prefetch(const CacheRequestHandle& request);
  bool alloc_prefetch_aux_staging(OngoingPrefetch& info, std::int64_t hit_tokens);
  void try_alloc_storage_hit(const std::shared_ptr<PrefetchOperation>& operation);
  void drain_and_alloc_storage_hit(std::int64_t n_storage_hit);
  void drain_ack_prefetch(std::int64_t n_ack_prefetch);
  bool host_only_mamba_checkpoint_ = false;
  AllocatorPort allocator_;
  std::int64_t page_size_;
  bool disable_ = false;
  std::int64_t checkpoint_grid_;
  std::vector<ComponentType> tree_components_;
  // The cache owns the component drivers; the tree core references them.
  std::array<std::unique_ptr<unified_cache::TreeComponent>, unified_cache::kNumComponentTypes>
      components_;
  std::vector<unified_cache::TreeComponent*> components_tuple_;
  std::unique_ptr<unified_cache::UnifiedTreeCore> tree_core_;
  // total_size() walks the whole tree; the scheduler reads both sums every
  // step, so one walk serves every read until the tree changes.
  mutable std::optional<std::pair<std::int64_t, std::int64_t>> total_size_;
};

// Evict until num_tokens new tokens (which every window keeps too) can be
// taken. Every allocator the port binds keeps pools of its own, so this asks
// the allocator (AllocatorPort::evict_to_free_tokens), which gives no
// answer: the result is always nullopt.
std::optional<bool> evict_to_free_tokens(UnifiedRadixCache* tree_cache,
                                         const UnifiedRadixCache::AllocatorPort& allocator,
                                         std::int64_t num_tokens);

// Before allocating num_tokens of KV, evict_to_free_tokens over a
// prefix-sharing cache's allocator; nullopt for a null or non-sharing cache.
std::optional<bool> evict_from_tree_cache(UnifiedRadixCache* tree_cache, std::int64_t num_tokens);

}  // namespace qvac_grid
