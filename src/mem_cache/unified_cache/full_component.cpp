#include "qvac_grid/mem_cache/unified_cache/full_component.h"

#include <algorithm>
#include <functional>
#include <stdexcept>
#include <string>

#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace qvac_grid::unified_cache {

FullComponent::FullComponent(UnifiedRadixCache& cache, const CacheInitParams& params)
    : TreeComponent(ComponentType::FULL, cache, params) {}

// Device-only and joint host/device validators.
MatchValidator FullComponent::create_match_validator(bool match_device_only) {
  return [match_device_only](const UnifiedTreeNode& node) {
    return node.component(ComponentType::FULL).value.has_value() ||
           (!match_device_only && node.backuped());
  };
}

void FullComponent::finalize_match_result_in_tree_core(
    TreeMatchResult& result, const MatchPrefixParams&,
    const std::vector<const IndexTensor*>&, std::size_t) {
  std::int64_t host_hit = 0;
  for (auto* node = result.best_match_node;
       node != result.last_device_node && node != tree_core->root_node;
       node = node->parent) {
    if (const auto& host = node->component(component_type()).host_value)
      host_hit += static_cast<std::int64_t>(host->size());
  }
  result.host_hit_length = std::max(result.host_hit_length, host_hit);
}

std::vector<PoolTransfer> FullComponent::build_hicache_transfers(
    const UnifiedTreeNode& node, CacheTransferPhase phase,
    std::optional<std::int32_t>, const PrefetchTransferArgs&) const {
  // The primary controller flow; storage phases use the tree's spec.
  if (phase != CacheTransferPhase::LOAD_BACK) return {};
  std::vector<const UnifiedTreeNode*> nodes;
  for (auto* cur = &node; cur->evicted(); cur = cur->parent) {
    if (!cur->component(component_type()).host_value)
      throw std::logic_error("FULL load-back requires a host value on every evicted edge");
    nodes.push_back(cur);
  }
  auto indices = std::make_shared<std::vector<std::int64_t>>();
  PoolTransfer transfer;
  transfer.name = "kv";
  transfer.nodes_to_load.emplace();
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
    const auto& host = *(*it)->component(component_type()).host_value;
    indices->insert(indices->end(), host.begin(), host.end());
    transfer.nodes_to_load->push_back((*it)->id);
  }
  transfer.host_indices = std::move(indices);
  return {std::move(transfer)};
}

// The new prefix node takes the child's lock_ref and the first split_len slots
// of its value.
void FullComponent::redistribute_on_node_split(UnifiedTreeNode& new_parent,
                                               UnifiedTreeNode& child) {
  const ComponentType ct = component_type();
  ComponentData& parent_cd = new_parent.component(ct);
  ComponentData& child_cd = child.component(ct);
  parent_cd.lock_ref = child_cd.lock_ref;
  parent_cd.host_lock_ref = child_cd.host_lock_ref;
  parent_cd.host_uuid = child_cd.host_uuid;
  child_cd.host_uuid.reset();
  const auto split_len = static_cast<std::ptrdiff_t>(new_parent.key.size());
  if (child_cd.value.has_value()) {
    IndexTensor& value = *child_cd.value;
    parent_cd.value.emplace(value.begin(), value.begin() + split_len);
    value.erase(value.begin(), value.begin() + split_len);
  }
  if (child_cd.host_value) {
    auto& value = *child_cd.host_value;
    parent_cd.host_value.emplace(value.begin(), value.begin() + split_len);
    value.erase(value.begin(), value.begin() + split_len);
  }
}

// The device value stays on the node: cascade_evict tombstones it (a deletion
// drops the node).
std::pair<std::int64_t, std::int64_t> FullComponent::evict_component(
    UnifiedTreeNode& node, ComponentFrees& device_frees, HostComponentFrees& host_frees, EvictLayer target) {
  const ComponentType ct = component_type();
  ComponentData& cd = node.component(ct);
  std::int64_t freed = 0;
  if (has_layer(target, EvictLayer::DEVICE) && cd.value.has_value()) {
    device_frees[ct].push_back(*cd.value);
    freed = static_cast<std::int64_t>(cd.value->size());
    tree_core->component_evictable_size_[index_of(ct)] -= freed;
  }
  std::int64_t host_freed = 0;
  if (has_layer(target, EvictLayer::HOST) && cd.host_value) {
    host_freed = static_cast<std::int64_t>(cd.host_value->size());
    host_frees[ct].push_back(std::move(*cd.host_value));
    cd.host_value.reset();
  }
  return {freed, host_freed};
}

int FullComponent::eviction_priority(bool is_leaf) const { return is_leaf ? 0 : 2; }

// A heap of the evictable device leaves by LRU priority (last_access_time;
// sessions are off).
void FullComponent::evict_device_start_impl(std::int64_t request_cnt) {
  evict_device_request_cnt_ = request_cnt;
  evict_device_last_node_ = nullptr;
  evict_device_heap_.clear();
  for (const RadixNodeId id : tree_core->evictable_device_leaves) {
    UnifiedTreeNode* node = tree_core->node_by_id(id);
    evict_device_heap_.push_back(HeapEntry{node->last_access_time, id, node});
  }
  std::make_heap(evict_device_heap_.begin(), evict_device_heap_.end(), std::greater<>{});
}

DeviceEvictionStep FullComponent::evict_device_next_node_impl(
    Tracker& tracker, ComponentFrees& /*device_frees*/, HostComponentFrees& /*host_frees*/) {
  const ComponentType ct = component_type();
  const UnifiedTreeNode* lv = evict_device_last_node_;
  if (lv != nullptr && lv->parent != nullptr &&
      tree_core->is_device_walk_candidate(lv->parent)) {
    evict_device_heap_.push_back(
        HeapEntry{lv->parent->last_access_time, lv->parent->id, lv->parent});
    std::push_heap(evict_device_heap_.begin(), evict_device_heap_.end(), std::greater<>{});
  }
  evict_device_last_node_ = nullptr;
  while (tracker[index_of(ct)] < evict_device_request_cnt_ && !evict_device_heap_.empty()) {
    std::pop_heap(evict_device_heap_.begin(), evict_device_heap_.end(), std::greater<>{});
    const HeapEntry x = evict_device_heap_.back();
    evict_device_heap_.pop_back();
    if (!tree_core->is_device_walk_candidate(x.node)) {
      continue;
    }
    evict_device_last_node_ = x.node;
    return x.id;
  }
  return {};
}

void FullComponent::evict_device_end_impl() {
  evict_device_heap_.clear();
  evict_device_last_node_ = nullptr;
}

// Path lock from node to root. The bottom device-evicted segment is counted
// too (no ledger move).
void FullComponent::acquire_component_lock(UnifiedTreeNode& node, IncLockRefResult& result,
                                             bool lock_host) {
  const ComponentType ct = component_type();
  if (lock_host) {
    auto& cd = node.component(ct);
    if (!cd.host_value && !tree_core->is_write_back) return;
    if (!cd.host_uuid) cd.host_uuid = tree_core->next_component_uuid();
    result.component_host_lock_uuids[index_of(ct)] = cd.host_uuid;
    ++cd.host_lock_ref;
    tree_core->update_evictable_leaf_sets(&node);
    return;
  }
  UnifiedTreeNode* const root = tree_core->root_node;
  UnifiedTreeNode* cur = &node;
  while (cur != root && !cur->component(ct).value.has_value()) {
    cur->component(ct).lock_ref += 1;
    cur = cur->parent;
  }
  std::int64_t delta = 0;
  while (cur != root) {
    ComponentData& cd = cur->component(ct);
    if (!cd.value.has_value()) {
      throw std::logic_error("FULL invariant broken: evicted ancestor " +
                             std::to_string(cur->id) + " above device-on segment");
    }
    if (cd.lock_ref == 0) {
      const auto key_len = static_cast<std::int64_t>(cd.value->size());
      tree_core->component_evictable_size_[index_of(ct)] -= key_len;
      tree_core->component_protected_size_[index_of(ct)] += key_len;
      delta += key_len;
    }
    cd.lock_ref += 1;
    tree_core->evictable_device_leaves.erase(cur->id);
    cur = cur->parent;
  }
  result.delta = delta;
}

// Path unlock from node to root.
void FullComponent::release_component_lock(UnifiedTreeNode& node,
                                           const DecLockRefParams& params, bool lock_host) {
  const ComponentType ct = component_type();
  if (lock_host) {
    const auto& receipt = params.component_host_lock_uuids[index_of(ct)];
    if (!receipt) return;  // This receipt never acquired FULL host.
    if (!*receipt) throw std::logic_error("FULL host receipt has no boundary");
    for (auto* cur = &node;; cur = cur->parent) {
      auto& cd = cur->component(ct);
      if (!cd.host_value && !tree_core->is_write_back) return;
      if (cd.host_lock_ref <= 0) throw std::logic_error("FULL host lock underflow");
      --cd.host_lock_ref;
      tree_core->update_evictable_leaf_sets(cur);
      if (cd.host_uuid == *receipt) break;
      if (!cur->parent) throw std::logic_error("FULL host receipt boundary not found");
    }
    return;
  }
  UnifiedTreeNode* const root = tree_core->root_node;
  for (UnifiedTreeNode* cur = &node; cur != root; cur = cur->parent) {
    ComponentData& cd = cur->component(ct);
    if (cd.lock_ref <= 0) {
      throw std::logic_error("FULL segment release hit lock_ref=0 on node " +
                             std::to_string(cur->id));
    }
    if (cd.lock_ref == 1 && cd.value.has_value()) {
      const auto key_len = static_cast<std::int64_t>(cd.value->size());
      tree_core->component_evictable_size_[index_of(ct)] += key_len;
      tree_core->component_protected_size_[index_of(ct)] -= key_len;
    }
    cd.lock_ref -= 1;
    if (cd.lock_ref == 0) {
      tree_core->update_evictable_leaf_sets(cur);
    }
  }
}

// Tree values are page-aligned copies of a KV row, freed as page-exact
// segments (one free per tensor, on FULL's own sub-pool); with SWA the full
// side alone, as the SWA component frees the SWA side.
void FullComponent::drive_host_eviction(std::int64_t count, Tracker& tracker,
    ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  std::vector<HeapEntry> heap;
  for (const auto id : tree_core->evictable_host_leaves) {
    auto* node = tree_core->node_by_id(id);
    heap.push_back({node->last_access_time, id, node});
  }
  std::make_heap(heap.begin(), heap.end(), std::greater<>{});
  while (tracker[index_of(component_type())] < count && !heap.empty()) {
    std::pop_heap(heap.begin(), heap.end(), std::greater<>{});
    auto* node = heap.back().node;
    heap.pop_back();
    if (!tree_core->evictable_host_leaves.contains(node->id)) continue;
    auto* parent = node->parent;
    tree_core->evict_host_leaf(node, tracker, device_frees, host_frees);
    if (parent && tree_core->evictable_host_leaves.contains(parent->id)) {
      heap.push_back({parent->last_access_time, parent->id, parent});
      std::push_heap(heap.begin(), heap.end(), std::greater<>{});
    }
  }
}

void FullComponent::apply_component_action(const CacheAction& action) {
  if (const auto* slot = std::get_if<FreeComponentDeviceSlot>(&action)) {
    const auto& port = cache_.allocator_port();
    const auto& free_kv = cache_.supports_swa() ? port.free_full_attn_kv : port.free_kv;
    for (const IndexTensor& indices : slot->indices) {
      if (free_kv) {
        free_kv(indices);
      }
    }
    return;
  }
  throw std::logic_error("FullComponent: unhandled ComponentAction");
}

// Commits the CPU-tier transfer phases.
void FullComponent::commit_hicache_transfer(UnifiedTreeNode& node, CacheTransferPhase phase,
    std::span<const PoolTransfer> transfers, std::vector<CacheAction>&,
    const PrefetchCommitArgs&) {
  if (phase == CacheTransferPhase::BACKUP_HOST) {
    if (!transfers.empty() && transfers.front().host_indices)
      node.component(component_type()).host_value = *transfers.front().host_indices;
    return;
  }
  if (transfers.empty() || !transfers.front().device_indices) {
    tree_core->update_evictable_leaf_sets(&node);
    return;
  }
  const auto& transfer = transfers.front();
  std::vector<UnifiedTreeNode*> loaded;
  std::size_t length = 0;
  if (transfer.nodes_to_load) for (auto id : *transfer.nodes_to_load) {
    auto* target = tree_core->node_by_id(id);
    const auto& host = target->component(component_type()).host_value;
    if (!host) throw std::logic_error("HiCache: FULL load source has no host slots");
    length += host->size();
    loaded.push_back(target);
  }
  if (length != transfer.device_indices->size())
    throw std::logic_error("HiCache: FULL load-back slot count differs from host chain");
  const auto indices = copy_device_indices(*transfer.device_indices);
  std::size_t offset = 0;
  for (auto* target : loaded) {
    auto& cd = target->component(component_type());
    const auto size = cd.host_value->size();
    cd.value.emplace(indices.begin() + offset, indices.begin() + offset + size);
    offset += size;
    auto& ledger = cd.lock_ref > 0 ? tree_core->component_protected_size_
                                   : tree_core->component_evictable_size_;
    ledger[index_of(component_type())] += static_cast<std::int64_t>(size);
    tree_core->update_evictable_leaf_sets(target);
  }
  tree_core->update_evictable_leaf_sets(&node);
}

}  // namespace qvac_grid::unified_cache
