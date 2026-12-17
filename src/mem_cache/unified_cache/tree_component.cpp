// The TreeComponent defaults.

#include "qvac_grid/mem_cache/unified_cache/tree_component.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

#include <limits>
#include <stdexcept>
#include <string>

#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"

namespace qvac_grid::unified_cache {

std::vector<PoolTransfer> TreeComponent::build_hicache_transfers(
    const UnifiedTreeNode&, CacheTransferPhase, std::optional<std::int32_t>,
    const PrefetchTransferArgs&) const {
  return {};
}
bool TreeComponent::needs_incremental_backup(const UnifiedTreeNode&) const { return false; }


TreeComponent::TreeComponent(ComponentType component_type, UnifiedRadixCache& cache,
                             const CacheInitParams& /*params*/)
    : cache_(cache), component_type_(component_type) {}

void TreeComponent::free_host_values(std::vector<HostIndexTensor> values) {
  const auto& group = cache_.host_pool_group();
  if (!group) return;
  for (auto& indices : values)
    group->free(std::make_shared<const HostIndexTensor>(std::move(indices)), host_pool_name());
}

TreeComponent::~TreeComponent() = default;

// HOST and ALL query the host layer.
bool TreeComponent::node_has_component_data(const UnifiedTreeNode& node,
                                            EvictLayer target) const {
  if (target == EvictLayer::DEVICE) {
    return node.component(component_type_).value.has_value();
  }
  return node.component(component_type_).host_value.has_value();
}

std::int64_t TreeComponent::value_len(const UnifiedTreeNode& node) const {
  const auto& value = node.component(component_type_).value;
  return value.has_value() ? static_cast<std::int64_t>(value->size()) : 0;
}

void TreeComponent::refresh_lru(LRURefreshPhase phase, UnifiedTreeNode& node,
                                UnifiedTreeNode& root_node) {
  switch (phase) {
    case LRURefreshPhase::WALKDOWN:
      if (!node.component(component_type_).value.has_value()) {
        return;
      }
      tree_core->lru_list(component_type_).reset_node_mru(&node);
      return;
    case LRURefreshPhase::MATCH_END:
      tree_core->lru_list(component_type_)
          .reset_node_and_parents_mru(&node, &root_node, [this](const UnifiedTreeNode& n) {
            return node_has_component_data(n);
          });
      return;
    case LRURefreshPhase::INSERT_END:
      // WALKDOWN already refreshed every node on the insert path.
      return;
  }
  throw std::invalid_argument("TreeComponent: unknown LRURefreshPhase");
}

void TreeComponent::finalize_match_result_in_tree_core(
    TreeMatchResult& /*result*/, const MatchPrefixParams& /*params*/,
    const std::vector<const IndexTensor*>& /*value_chunks*/, std::size_t /*best_value_len*/) {}

void TreeComponent::finalize_match_result_in_cache(const MatchPrefixParams& /*params*/,
                                                   UnifiedMatchResult& /*result*/) {}

std::int64_t TreeComponent::update_component_on_insert_overlap(
    UnifiedTreeNode& /*node*/, std::int64_t prefix_len, std::int64_t /*total_prefix_len*/,
    std::span<const std::int32_t> /*value_slice*/, const InsertParams& /*params*/,
    UnifiedInsertResult& /*result*/, std::vector<CacheAction>& /*cache_actions*/) {
  return prefix_len;
}

void TreeComponent::recover_after_unevict(UnifiedTreeNode& /*node*/,
                                          std::int64_t /*prefix_len*/,
                                          std::int64_t /*total_prefix_len*/,
                                          const InsertParams& /*params*/,
                                          UnifiedInsertResult& /*result*/,
                                          std::vector<CacheAction>& /*cache_actions*/) {}

void TreeComponent::commit_insert_component_data(UnifiedTreeNode& /*node*/,
                                                 bool /*is_new_leaf*/,
                                                 const InsertParams& /*params*/,
                                                 UnifiedInsertResult& /*result*/,
                                                 std::vector<CacheAction>& /*cache_actions*/) {}

int TreeComponent::eviction_priority(bool /*is_leaf*/) const { return 0; }

void TreeComponent::evict_device_start(std::int64_t request_cnt) {
  if (is_evict_device_ongoing_) {
    throw std::logic_error(std::string(to_string(component_type_)) +
                           " device eviction already in progress");
  }
  evict_device_start_impl(request_cnt);
  is_evict_device_ongoing_ = true;
}

// One step; returns a device leaf, if selected.
DeviceEvictionStep TreeComponent::evict_device_next_node(
    Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  if (!is_evict_device_ongoing_) {
    throw std::logic_error(std::string(to_string(component_type_)) +
                           " device eviction not started");
  }
  return evict_device_next_node_impl(tracker, device_frees, host_frees);
}

void TreeComponent::evict_device_end() {
  if (!is_evict_device_ongoing_) {
    throw std::logic_error(std::string(to_string(component_type_)) +
                           " device eviction not started");
  }
  evict_device_end_impl();
  is_evict_device_ongoing_ = false;
}

void TreeComponent::drive_host_eviction(std::int64_t, Tracker&, ComponentFrees&,
                                        HostComponentFrees&) {}

void TreeComponent::release_window_lock(UnifiedTreeNode& /*node*/,
                                        std::optional<std::int64_t> /*swa_uuid_for_lock*/,
                                        ComponentFrees& /*device_frees*/) {
  throw std::logic_error(std::string(to_string(component_type_)) +
                         " has no sliding-window lock");
}

void TreeComponent::apply_component_action(const CacheAction& /*action*/) {
  throw std::logic_error(std::string(to_string(component_type_)) +
                         " cannot apply this component action");
}

void TreeComponent::commit_hicache_transfer(UnifiedTreeNode&, CacheTransferPhase,
    std::span<const PoolTransfer>, std::vector<CacheAction>&, const PrefetchCommitArgs&) {}

IndexTensor TreeComponent::copy_device_indices(std::span<const std::int64_t> indices) {
  IndexTensor result;
  result.reserve(indices.size());
  for (auto index : indices) {
    if (index < 0 || index > std::numeric_limits<std::int32_t>::max())
      throw std::logic_error("HiCache: device slot exceeds the native index range");
    result.push_back(static_cast<std::int32_t>(index));
  }
  return result;
}

}  // namespace qvac_grid::unified_cache
