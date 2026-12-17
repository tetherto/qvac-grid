#pragma once

// The sliding-window-attention component of the unified radix cache. A
// node's SWA value is its tokens' SWA pool slots (the full slots translated
// through the SWA allocator's full-to-SWA mapping), independent of the full
// value on the same node. Evicting SWA from an internal node tombstones it
// (the SWA value goes, the full value stays); a match needs a sliding
// window of SWA data above its last node; a lock pins the window-long
// segment above the node, bounded by a uuid stamped on its oldest node.
//
// HiCache: host values/LRUs, receipts, matching, CPU-tier transfer
// plans/commits, host eviction and the storage phases (BACKUP_STORAGE writes
// the node's trailing host pages; PREFETCH stages at most one window and
// commits it all-or-nothing). Not implemented: the external linker, sessions
// (coverage, the LRU cursor partition), the unified-memory allocator's page
// rebind, adopted-range tracking, and the request-lifecycle hooks
// (prepare_for_caching_req, free_out_of_window_slots,
// cleanup_after_caching_req), which belong to the request cache.

#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/unified_cache/tree_component.h"

namespace qvac_grid::unified_cache {

class SWAComponent final : public TreeComponent {
 public:
  std::string host_pool_name() const override { return pool_name_; }
  // Needs a positive sliding_window_size and an allocator port bound to an
  // SWATokenToKVPoolAllocator.
  SWAComponent(UnifiedRadixCache& cache, const CacheInitParams& params);

  [[nodiscard]] std::int64_t sliding_window_size() const noexcept { return sliding_window_size_; }
  // The window in pages, rounded up.
  [[nodiscard]] std::int64_t full_window_pages() const noexcept { return full_window_pages_; }

  // At most one window of the prefetched span, from the SWA host pool.
  PreparePrefetchResult prepare_prefetch(RadixNodeId node, std::int64_t prefetch_tokens) override;
  HostIndices alloc_prefetch_staging(std::int64_t num_tokens) override;

  void refresh_lru(LRURefreshPhase phase, UnifiedTreeNode& node,
                   UnifiedTreeNode& root_node) override;
  MatchValidator create_match_validator(bool match_device_only) override;
  void commit_hicache_transfer(UnifiedTreeNode& node, CacheTransferPhase phase,
      std::span<const PoolTransfer> transfers, std::vector<CacheAction>& cache_actions,
      const PrefetchCommitArgs& prefetch = {}) override;
  std::vector<PoolTransfer> build_hicache_transfers(
      const UnifiedTreeNode& node, CacheTransferPhase phase,
      std::optional<std::int32_t> mamba_pool_idx = {},
      const PrefetchTransferArgs& prefetch = {}) const override;
  void finalize_match_result_in_tree_core(TreeMatchResult& result,
                                          const MatchPrefixParams& params,
                                          const std::vector<const IndexTensor*>& value_chunks,
                                          std::size_t best_value_len) override;
  std::int64_t update_component_on_insert_overlap(
      UnifiedTreeNode& node, std::int64_t prefix_len, std::int64_t total_prefix_len,
      std::span<const std::int32_t> value_slice, const InsertParams& params,
      UnifiedInsertResult& result, std::vector<CacheAction>& cache_actions) override;
  void recover_after_unevict(UnifiedTreeNode& node, std::int64_t prefix_len,
                             std::int64_t total_prefix_len, const InsertParams& params,
                             UnifiedInsertResult& result,
                             std::vector<CacheAction>& cache_actions) override;
  void commit_insert_component_data(UnifiedTreeNode& node, bool is_new_leaf,
                                    const InsertParams& params, UnifiedInsertResult& result,
                                    std::vector<CacheAction>& cache_actions) override;
  void redistribute_on_node_split(UnifiedTreeNode& new_parent,
                                  UnifiedTreeNode& child) override;
  std::pair<std::int64_t, std::int64_t> evict_component(UnifiedTreeNode& node,
                                                        ComponentFrees& device_frees,
                                                        HostComponentFrees& host_frees,
                                                        EvictLayer target) override;
  [[nodiscard]] int eviction_priority(bool is_leaf) const override;
  void acquire_component_lock(UnifiedTreeNode& node, IncLockRefResult& result,
                              bool lock_host = false) override;
  void release_component_lock(UnifiedTreeNode& node, const DecLockRefParams& params,
                              bool lock_host = false) override;
  void release_window_lock(UnifiedTreeNode& node, std::optional<std::int64_t> swa_uuid_for_lock,
                           ComponentFrees& device_frees) override;
  void drive_host_eviction(std::int64_t num_tokens, Tracker& tracker,
      ComponentFrees& device_frees, HostComponentFrees& host_frees) override;
  void apply_component_action(const CacheAction& action) override;

  void set_device_eviction_cursor(UnifiedTreeNode* node) override {
    evict_device_cursor_ = node;
  }

 protected:
  void evict_device_start_impl(std::int64_t request_cnt) override;
  DeviceEvictionStep evict_device_next_node_impl(
      Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees) override;
  void evict_device_end_impl() override;

  bool needs_incremental_backup(const UnifiedTreeNode& node) const override;

 private:
  std::string pool_name_;
  std::vector<const UnifiedTreeNode*> collect_unbacked_swa_nodes(const UnifiedTreeNode& node) const;
  [[nodiscard]] IndexTensor translate_full_to_swa(const IndexTensor& full_indices) const;
  // Cap a fresh in-window leaf at one page-aligned window; returns the
  // split-off parent (the older window), if any.
  UnifiedTreeNode* maybe_split_leaf_for_swa_lock(UnifiedTreeNode& leaf,
                                                  std::vector<CacheAction>& cache_actions);
  void release_swa_host(std::span<const std::int64_t> host_indices,
                        std::vector<CacheAction>& cache_actions) const;
  void attach_swa_host_value(UnifiedTreeNode& node, std::span<const std::int64_t> host_indices);
  void commit_prefetch(UnifiedTreeNode& anchor, std::span<const PoolTransfer> transfers,
                       std::vector<CacheAction>& cache_actions, const PrefetchCommitArgs& prefetch);

  std::int64_t sliding_window_size_;
  std::int64_t full_window_pages_;
  std::int64_t evict_device_request_cnt_ = 0;
  // Re-checked with in_list after each step; a node deleted meanwhile stays
  // allocated until the walk ends (UnifiedTreeCore retired nodes).
  UnifiedTreeNode* evict_device_cursor_ = nullptr;
};

}  // namespace qvac_grid::unified_cache
