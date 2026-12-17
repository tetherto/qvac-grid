#pragma once

// The full-attention KV component. Its values are KV token slots, one per
// token; it is evicted through the evictable device-leaf set (no LRU) and
// path-locks from a node to the root.
//
// Host locks, split state and CPU-tier transfer commits are present.
// Still pending: the linker hooks, free_host_values and the
// session-ref eviction ordering.

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "qvac_grid/mem_cache/unified_cache/tree_component.h"

namespace qvac_grid::unified_cache {

class FullComponent final : public TreeComponent {
 public:
  std::string host_pool_name() const override { return "kv"; }
  FullComponent(UnifiedRadixCache& cache, const CacheInitParams& params);

  MatchValidator create_match_validator(bool match_device_only) override;
  void commit_hicache_transfer(UnifiedTreeNode& node, CacheTransferPhase phase,
      std::span<const PoolTransfer> transfers, std::vector<CacheAction>& cache_actions,
      const PrefetchCommitArgs& prefetch = {}) override;
  std::vector<PoolTransfer> build_hicache_transfers(
      const UnifiedTreeNode& node, CacheTransferPhase phase,
      std::optional<std::int32_t> mamba_pool_idx = {},
      const PrefetchTransferArgs& prefetch = {}) const override;
  void finalize_match_result_in_tree_core(TreeMatchResult& result,
      const MatchPrefixParams& params, const std::vector<const IndexTensor*>& value_chunks,
      std::size_t best_value_len) override;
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
  void drive_host_eviction(std::int64_t num_tokens, Tracker& tracker,
      ComponentFrees& device_frees, HostComponentFrees& host_frees) override;
  void apply_component_action(const CacheAction& action) override;

 protected:
  void evict_device_start_impl(std::int64_t request_cnt) override;
  DeviceEvictionStep evict_device_next_node_impl(
      Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees) override;
  void evict_device_end_impl() override;

 private:
  // (last_access_time, node) min-heap kept as a heapified vector; ties (none in
  // practice: access times are unique) break by node id. The vector keeps its
  // capacity across walks.
  struct HeapEntry {
    double priority;
    RadixNodeId id;
    UnifiedTreeNode* node;
    bool operator>(const HeapEntry& other) const {
      return priority != other.priority ? priority > other.priority : id > other.id;
    }
  };
  std::int64_t evict_device_request_cnt_ = 0;
  // The previous step's victim; deleted since, but kept allocated until the
  // walk ends (UnifiedTreeCore retired nodes).
  UnifiedTreeNode* evict_device_last_node_ = nullptr;
  std::vector<HeapEntry> evict_device_heap_;
};

}  // namespace qvac_grid::unified_cache
