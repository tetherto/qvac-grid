#pragma once

// The Mamba / linear-attention recurrent-state component. Its value is one
// state slot on the node that ends a cached sequence (prefix nodes created by
// a split are tombstones); it is evicted from its own LRU and locks only the
// node itself.
//
// Host locks, split state, host LRUs and CPU-tier transfer commits are present.
// Pending: host eviction hooks, sessions, the external linker,
// the int8 checkpoint pool, and the request-lifecycle hooks
// (prepare_for_caching_req / cleanup_after_caching_req, which
// HybridPrefixCache runs). finalize_match_result_in_cache runs with
// cow_mamba=False: it hands the copy-on-write source slot to the caller in
// UnifiedMatchResult::mamba_value instead of allocating the request's slot.

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/unified_cache/tree_component.h"

namespace qvac_grid::unified_cache {

class MambaComponent final : public TreeComponent {
 public:
  PrepareLoadBackResult prepare_load_back(RadixNodeId node, HybridCacheRequest* req) override;
  void finalize_load_back(HybridCacheRequest* req, const PrepareLoadBackResult& prep,
                          bool success) override;
  std::string host_pool_name() const override { return "mamba"; }
  // One state slot per fetch, allocated once the storage hit is known.
  PreparePrefetchResult prepare_prefetch(RadixNodeId node, std::int64_t prefetch_tokens) override;
  HostIndices alloc_prefetch_staging(std::int64_t num_tokens) override;
  MambaComponent(UnifiedRadixCache& cache, const CacheInitParams& params);

  // The checkpoint grid: lcm(mamba_cache_chunk_size, page_size).
  [[nodiscard]] std::int64_t mamba_checkpoint_grid() const noexcept {
    return mamba_checkpoint_grid_;
  }

  [[nodiscard]] bool mamba_host_only_checkpoint() const noexcept { return host_only_checkpoint_; }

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
  void finalize_match_result_in_cache(const MatchPrefixParams& params,
                                      UnifiedMatchResult& result) override;
  void commit_insert_component_data(UnifiedTreeNode& node, bool is_new_leaf,
                                    const InsertParams& params, UnifiedInsertResult& result,
                                    std::vector<CacheAction>& cache_actions) override;
  void redistribute_on_node_split(UnifiedTreeNode& new_parent,
                                  UnifiedTreeNode& child) override;
  std::pair<std::int64_t, std::int64_t> evict_component(UnifiedTreeNode& node,
                                                        ComponentFrees& device_frees,
                                                        HostComponentFrees& host_frees,
                                                        EvictLayer target) override;
  void acquire_component_lock(UnifiedTreeNode& node, IncLockRefResult& result,
                              bool lock_host = false) override;
  void release_component_lock(UnifiedTreeNode& node, const DecLockRefParams& params,
                              bool lock_host = false) override;
  void drive_host_eviction(std::int64_t num_tokens, Tracker& tracker,
      ComponentFrees& device_frees, HostComponentFrees& host_frees) override;
  void apply_component_action(const CacheAction& action) override;
  bool needs_incremental_backup(const UnifiedTreeNode& node) const override;
  ComponentFrees evict_excess_path_states(RadixNodeId tail);

  void set_device_eviction_cursor(UnifiedTreeNode* node) override {
    evict_device_cursor_ = node;
  }

 protected:
  void evict_device_start_impl(std::int64_t request_cnt) override;
  DeviceEvictionStep evict_device_next_node_impl(
      Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees) override;
  void evict_device_end_impl() override;

 private:
  bool host_only_checkpoint_;
  std::int64_t mamba_cache_chunk_size_;
  std::int64_t mamba_checkpoint_grid_;
  std::int64_t mamba_max_states_per_path_;
  std::int64_t evict_device_request_cnt_ = 0;
  // Re-checked with in_list after each step; a node deleted meanwhile stays
  // allocated until the walk ends (UnifiedTreeCore retired nodes).
  UnifiedTreeNode* evict_device_cursor_ = nullptr;
};

}  // namespace qvac_grid::unified_cache
