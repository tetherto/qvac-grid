#include "qvac_grid/mem_cache/unified_cache/swa_component.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <variant>

#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace qvac_grid::unified_cache {

namespace {

IndexTensor tensor_of(std::span<const std::int32_t> values) {
  return IndexTensor(values.begin(), values.end());
}

}  // namespace

// __init__.
SWAComponent::SWAComponent(UnifiedRadixCache& cache, const CacheInitParams& params)
    : TreeComponent(ComponentType::SWA, cache, params),
      pool_name_(params.swa_host_pool_name),
      sliding_window_size_(0),
      full_window_pages_(0) {
  const UnifiedRadixCache::AllocatorPort& port = cache.allocator_port();
  if (!port.translate_full_to_swa || !port.set_full_to_swa_mapping ||
      !port.clear_full_to_swa_mapping || !port.free_swa_kv || !port.free_full_kv ||
      !port.free_full_attn_kv) {
    throw std::invalid_argument(
        "SWAComponent requires an SWATokenToKVPoolAllocator: bind the allocator port with "
        "UnifiedRadixCache::swa_allocator_port");
  }
  if (!params.sliding_window_size.has_value() || *params.sliding_window_size <= 0) {
    throw std::invalid_argument("SWAComponent requires a positive sliding_window_size");
  }
  if (params.page_size <= 0) {
    throw std::invalid_argument("SWAComponent: page_size must be positive");
  }
  sliding_window_size_ = *params.sliding_window_size;
  full_window_pages_ = (sliding_window_size_ + params.page_size - 1) / params.page_size;
}

IndexTensor SWAComponent::translate_full_to_swa(const IndexTensor& full_indices) const {
  return cache_.allocator_port().translate_full_to_swa(full_indices);
}

// walking down refreshes nothing (most visited ancestors lie outside
// the window and must stay evictable); a match or insert end refreshes the
// node and its ancestors within the window plus a page.
void SWAComponent::refresh_lru(LRURefreshPhase phase, UnifiedTreeNode& node,
                               UnifiedTreeNode& root_node) {
  switch (phase) {
    case LRURefreshPhase::WALKDOWN:
      return;
    case LRURefreshPhase::MATCH_END:
    case LRURefreshPhase::INSERT_END:
      tree_core->lru_list(component_type())
          .reset_node_and_window_ancestors_mru(
              &node, &root_node, sliding_window_size_ + tree_core->page_size,
              [this](const UnifiedTreeNode& n) { return node_has_component_data(n); });
      return;
  }
  throw std::invalid_argument("SWAComponent: unknown LRURefreshPhase");
}

// a node is a valid match end once the contiguous SWA data above it
// (counted in key tokens since the last tombstone) covers the window; before
// the first tombstone every node is valid. Host-aware validation counts backed windows.
MatchValidator SWAComponent::create_match_validator(bool match_device_only) {
  const ComponentType ct = component_type();
  return [ct, match_device_only, window = sliding_window_size_, unbounded = true,
          len = std::int64_t{0}](const UnifiedTreeNode& node) mutable {
    const auto& cd = node.component(ct);
    if (!cd.value && (match_device_only || !cd.host_value)) {
      unbounded = false;  // state["len"] = 0
      len = 0;
      return false;
    }
    if (unbounded) {
      return true;  // inf + len(key) >= window
    }
    len += static_cast<std::int64_t>(node.key.size());
    return len >= window;
  };
}

std::vector<const UnifiedTreeNode*> SWAComponent::collect_unbacked_swa_nodes(
    const UnifiedTreeNode& node) const {
  if (!tree_core->has_swa_host_pool) return {};
  if (tree_core->is_host_memory_buffer_only)
    return node.component(component_type()).value ? std::vector{&node} :
                                                  std::vector<const UnifiedTreeNode*>{};
  std::vector<const UnifiedTreeNode*> nodes;
  std::int64_t covered = 0;
  for (auto* cur = &node; cur != tree_core->root_node && covered < sliding_window_size_;
       cur = cur->parent) {
    if (cur->write_through_pending_id && !tree_core->is_round_write_pending(*cur)) break;
    const auto& cd = cur->component(component_type());
    if (cd.value) covered += static_cast<std::int64_t>(cd.value->size());
    else if (cd.host_value) covered += static_cast<std::int64_t>(cd.host_value->size());
    else break;
    if (cd.value && !cd.host_value) nodes.push_back(cur);
  }
  return nodes;
}

bool SWAComponent::needs_incremental_backup(const UnifiedTreeNode& node) const {
  return !collect_unbacked_swa_nodes(node).empty();
}

// A device-only SWA ring has nothing to prefetch.
PreparePrefetchResult SWAComponent::prepare_prefetch(RadixNodeId, std::int64_t prefetch_tokens) {
  if (!tree_core->has_swa_host_pool) return {};
  const auto num_pages = std::min(prefetch_tokens / tree_core->page_size, full_window_pages_);
  return PreparePrefetchResult{num_pages * tree_core->page_size};
}

HostIndices SWAComponent::alloc_prefetch_staging(std::int64_t num_tokens) {
  if (!tree_core->has_swa_host_pool)
    throw std::logic_error("SWAComponent: prefetch staging without an SWA host pool");
  auto& group = *cache_.host_pool_group();
  auto host_indices = group.alloc(num_tokens, pool_name_);
  if (!host_indices) {
    cache_.evict_host(num_tokens, component_type());
    host_indices = group.alloc(num_tokens, pool_name_);
  }
  return host_indices;
}

std::vector<PoolTransfer> SWAComponent::build_hicache_transfers(
    const UnifiedTreeNode& node, CacheTransferPhase phase,
    std::optional<std::int32_t>, const PrefetchTransferArgs& prefetch) const {
  if (!tree_core->has_swa_host_pool && tree_core->enable_hicache) return {};
  const auto page = tree_core->page_size;
  // BACKUP_STORAGE: the node's trailing host pages, keyed by the node's last
  // page hashes.
  if (phase == CacheTransferPhase::BACKUP_STORAGE) {
    const auto& cd = node.component(component_type());
    if (!cd.host_value || !node.hash_value || node.hash_value->empty()) return {};
    const auto num_pages = static_cast<std::int64_t>(cd.host_value->size()) / page;
    if (num_pages == 0) return {};
    PoolTransfer transfer;
    transfer.name = pool_name_;
    transfer.host_indices = std::make_shared<const std::vector<std::int64_t>>(
        cd.host_value->end() - num_pages * page, cd.host_value->end());
    const auto& hashes = *node.hash_value;
    const auto keep = std::min<std::size_t>(static_cast<std::size_t>(num_pages), hashes.size());
    transfer.keys = std::vector<std::string>(hashes.end() - static_cast<std::ptrdiff_t>(keep), hashes.end());
    transfer.hit_policy = PoolHitPolicy::TrailingPages;
    return {std::move(transfer)};
  }
  // PREFETCH: staging is allocated once the hit is known; the placeholders
  // carry the planned page count and sync_trailing_keys fills the real hashes.
  if (phase == CacheTransferPhase::PREFETCH) {
    const auto num_pages = prefetch.staging_tokens / page;
    if (num_pages == 0) return {};
    PoolTransfer transfer;
    transfer.name = pool_name_;
    transfer.keys = std::vector<std::string>(static_cast<std::size_t>(num_pages), "__placeholder__");
    transfer.hit_policy = PoolHitPolicy::TrailingPages;
    return {std::move(transfer)};
  }
  std::vector<const UnifiedTreeNode*> nodes;
  if (phase == CacheTransferPhase::BACKUP_HOST) nodes = collect_unbacked_swa_nodes(node);
  else {
    std::int64_t covered = 0;
    for (auto* cur = &node; cur != tree_core->root_node && covered < sliding_window_size_;
         cur = cur->parent) {
      const auto& cd = cur->component(component_type());
      if (cd.value) covered += static_cast<std::int64_t>(cd.value->size());
      else if (cd.host_value) {
        covered += static_cast<std::int64_t>(cd.host_value->size());
        nodes.push_back(cur);
      } else throw std::logic_error("SWA load-back requires a backed trailing window");
    }
  }
  if (nodes.empty()) return {};
  auto indices = std::make_shared<std::vector<std::int64_t>>();
  PoolTransfer transfer;
  transfer.name = pool_name_;
  transfer.nodes_to_load.emplace();
  for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
    const auto& cd = (*it)->component(component_type());
    if (phase == CacheTransferPhase::BACKUP_HOST)
      indices->insert(indices->end(), cd.value->begin(), cd.value->end());
    else indices->insert(indices->end(), cd.host_value->begin(), cd.host_value->end());
    transfer.nodes_to_load->push_back((*it)->id);
  }
  if (phase == CacheTransferPhase::BACKUP_HOST) transfer.device_indices = std::move(indices);
  else transfer.host_indices = std::move(indices);
  return {std::move(transfer)};
}

// the branching point is the last page-aligned position within the
// full hit beyond the reusable SWA window. The host-hit walk is HiCache's.
void SWAComponent::finalize_match_result_in_tree_core(
    TreeMatchResult& result, const MatchPrefixParams& /*params*/,
    const std::vector<const IndexTensor*>& /*value_chunks*/, std::size_t /*best_value_len*/) {
  const std::int64_t swa_boundary_len =
      static_cast<std::int64_t>(result.device_indices.size()) + result.host_hit_length;
  const std::int64_t page = tree_core->page_size;
  const std::int64_t aligned_seqlen = (result.full_kv_hit_length / page) * page;
  if (aligned_seqlen > swa_boundary_len) {
    result.swa_branching_seqlen = aligned_seqlen;
  } else {
    result.swa_branching_seqlen.reset();
  }
  // No host payload exists before HiCache attachment; preserve the GPU-only
  // finalizer's constant-time path.
  if (!tree_core->enable_hicache) return;
  std::int64_t window_tokens = 0, host_hit = 0;
  for (auto* node = result.best_match_node;
       node != tree_core->root_node && window_tokens < sliding_window_size_;
       node = node->parent) {
    const auto& cd = node->component(component_type());
    if (cd.value) window_tokens += static_cast<std::int64_t>(cd.value->size());
    else if (cd.host_value) {
      const auto count = static_cast<std::int64_t>(cd.host_value->size());
      window_tokens += count;
      host_hit += count;
    } else break;
  }
  result.window_host_hit_lengths[index_of(component_type())] = host_hit;
}

// an insert over an SWA tombstone recovers the tombstone from the
// request's fresh KV for the part inside the request's live window: the node
// takes the request's full slots (its old full slots, whose SWA peers are
// gone, are freed full-only) and rebuilds SWA from them; a locked full is
// kept and pointed at the request's SWA slots instead
// (RecoverSWAWithLockedFull). Returns the index within value_slice from
// which this component took ownership.
std::int64_t SWAComponent::update_component_on_insert_overlap(
    UnifiedTreeNode& node, std::int64_t prefix_len, std::int64_t total_prefix_len,
    std::span<const std::int32_t> value_slice, const InsertParams& params,
    UnifiedInsertResult& result, std::vector<CacheAction>& cache_actions) {
  if (params.prev_prefix_len >= total_prefix_len + prefix_len) {
    return prefix_len;
  }
  if (node.component(component_type()).value.has_value()) {
    return prefix_len;  // not a tombstone
  }
  // e7c55f695: the protected prefix contains the node's own canonical FULL
  // IDs. Recovering below it can free those IDs while the tree still owns them.
  const std::int64_t swa_evicted_seqlen = std::max(
      params.get_evicted_seqlen(component_type()), params.prev_prefix_len);
  // A locked tombstone is legal (segment locks count every node); the full
  // swap below is safe because full lock_ref >= swa lock_ref, so a node with
  // a locked SWA always takes the Recover branch.
  if (swa_evicted_seqlen % tree_core->page_size != 0) {
    throw std::logic_error("swa: swa_evicted_seqlen must be page-aligned, swa_evicted_seqlen=" +
                           std::to_string(swa_evicted_seqlen));
  }
  if (!node.component(BASE_COMPONENT_TYPE).value.has_value()) {
    throw std::logic_error("SWAComponent: insert overlap on a node without a full value");
  }

  if (swa_evicted_seqlen <= total_prefix_len) {
    // Branch 1: the whole value_slice is inside the SWA window: recover.
    result.record_adopted_range(component_type(), total_prefix_len, total_prefix_len + prefix_len);
    ComponentData& full_cd = node.component(BASE_COMPONENT_TYPE);
    IndexTensor old_full = *full_cd.value;
    if (full_cd.lock_ref > 0) {
      cache_actions.emplace_back(
          RecoverSWAWithLockedFull{node.id, std::move(old_full), tensor_of(value_slice)});
      return 0;
    }
    result.record_adopted_range(BASE_COMPONENT_TYPE, total_prefix_len, total_prefix_len + prefix_len);
    full_cd.value = tensor_of(value_slice);
    cache_actions.emplace_back(FreeDeviceKVFullOnly{{std::move(old_full)}});
    cache_actions.emplace_back(SWARebuild{node.id, tensor_of(value_slice)});
    return 0;
  }
  if (swa_evicted_seqlen < total_prefix_len + prefix_len) {
    // Branch 2: value_slice[start_idx:] is inside the SWA window: split at
    // the floor and recover the deeper part (`node` stays the deeper part).
    const std::int64_t start_idx = swa_evicted_seqlen - total_prefix_len;
    result.record_adopted_range(component_type(), swa_evicted_seqlen, total_prefix_len + prefix_len);
    const bool is_locked = node.component(BASE_COMPONENT_TYPE).lock_ref > 0;
    const IndexTensor& full_value = *node.component(BASE_COMPONENT_TYPE).value;
    IndexTensor old_full(full_value.begin() + start_idx, full_value.end());
    tree_core->split_node(&node, static_cast<std::size_t>(start_idx), &cache_actions);
    IndexTensor new_full = tensor_of(value_slice.subspan(static_cast<std::size_t>(start_idx)));
    if (is_locked) {
      cache_actions.emplace_back(
          RecoverSWAWithLockedFull{node.id, std::move(old_full), std::move(new_full)});
      return start_idx;
    }
    result.record_adopted_range(BASE_COMPONENT_TYPE, swa_evicted_seqlen, total_prefix_len + prefix_len);
    node.component(BASE_COMPONENT_TYPE).value = new_full;
    cache_actions.emplace_back(FreeDeviceKVFullOnly{{std::move(old_full)}});
    cache_actions.emplace_back(SWARebuild{node.id, std::move(new_full)});
    return start_idx;
  }
  // Branch 3: the whole value_slice is outside the SWA window: not consumed.
  return prefix_len;
}

// after an uneviction restored the full value from the request's KV,
// rebuild SWA from it for the in-window part, preserving host payloads.
void SWAComponent::recover_after_unevict(UnifiedTreeNode& node, std::int64_t prefix_len,
                                         std::int64_t total_prefix_len,
                                         const InsertParams& params,
                                         UnifiedInsertResult& result,
                                         std::vector<CacheAction>& cache_actions) {
  if (node.component(component_type()).value.has_value()) {
    return;
  }
  const std::int64_t swa_evicted_seqlen = params.get_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA);
  if (swa_evicted_seqlen % tree_core->page_size != 0) {
    throw std::logic_error("swa: swa_evicted_seqlen must be page-aligned, swa_evicted_seqlen=" +
                           std::to_string(swa_evicted_seqlen));
  }
  if (swa_evicted_seqlen <= total_prefix_len) {
    // The whole node is inside the SWA window.
  } else if (swa_evicted_seqlen < total_prefix_len + prefix_len) {
    tree_core->split_node(&node, static_cast<std::size_t>(swa_evicted_seqlen - total_prefix_len), &cache_actions);
  } else {
    return;
  }
  cache_actions.emplace_back(SWARebuild{node.id, *node.component(BASE_COMPONENT_TYPE).value});
  result.record_adopted_range(component_type(), std::max(total_prefix_len, swa_evicted_seqlen),
                              total_prefix_len + prefix_len);
}

// a new leaf straddling the request's SWA floor splits there (the
// out-of-window parent stays a tombstone), is capped at one window, and
// rebuilds SWA on the in-window node(s), the older prefix first so the
// in-window tail lands more-MRU.
void SWAComponent::commit_insert_component_data(UnifiedTreeNode& node, bool is_new_leaf,
                                                const InsertParams& params,
                                                UnifiedInsertResult& result,
                                                std::vector<CacheAction>& cache_actions) {
  if (params.swa_branching_seqlen.has_value()) {
    // len(params.key): callers insert page-aligned keys.
    result.swa_branch_inserted =
        static_cast<std::int64_t>(params.key.size()) >= *params.swa_branching_seqlen;
  }
  if (!is_new_leaf) {
    return;
  }
  const std::int64_t node_start = result.prefix_len;
  const auto node_end = node_start + static_cast<std::int64_t>(node.key.size());
  const std::int64_t split_pos = params.get_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA) - node_start;
  if (split_pos >= static_cast<std::int64_t>(node.key.size())) {
    return;  // the whole leaf is outside the SWA window: a tombstone
  }
  if (split_pos > 0) {
    // The out-of-window parent is a tombstone; `node` becomes the child.
    tree_core->split_node(&node, static_cast<std::size_t>(split_pos), &cache_actions);
  }
  if (UnifiedTreeNode* capped_parent = maybe_split_leaf_for_swa_lock(node, cache_actions)) {
    cache_actions.emplace_back(
        SWARebuild{capped_parent->id, *capped_parent->component(BASE_COMPONENT_TYPE).value});
  }
  cache_actions.emplace_back(SWARebuild{node.id, *node.component(BASE_COMPONENT_TYPE).value});
  result.record_adopted_range(component_type(), std::max(node_start,
      params.get_evicted_seqlen(component_type())), node_end);
}

// a lock on the capped leaf pins one window of SWA pool, not the whole
// (long chunked-prefill) leaf. The SWA value is stamped later, so this runs
// on the tombstone leaf.
UnifiedTreeNode* SWAComponent::maybe_split_leaf_for_swa_lock(
    UnifiedTreeNode& leaf, std::vector<CacheAction>& cache_actions) {
  if (&leaf == tree_core->root_node || leaf.component(component_type()).lock_ref > 0) {
    return nullptr;
  }
  const std::int64_t page = tree_core->page_size;
  // Smallest page-aligned size that still covers the sliding window.
  const std::int64_t tail_size = (sliding_window_size_ + page - 1) / page * page;
  const auto leaf_len = static_cast<std::int64_t>(leaf.key.size());
  if (leaf_len <= tail_size) {
    return nullptr;
  }
  const std::int64_t split_at = leaf_len - tail_size;
  if (page > 1 && (split_at % page != 0 || leaf_len % page != 0)) {
    return nullptr;
  }
  return tree_core->split_node(&leaf, static_cast<std::size_t>(split_at), &cache_actions);
}

// the new prefix node takes the child's lock count, the first
// split_len SWA slots, and the window-boundary uuid (the node's older edge
// moves to the parent).
void SWAComponent::redistribute_on_node_split(UnifiedTreeNode& new_parent,
                                              UnifiedTreeNode& child) {
  const ComponentType ct = component_type();
  ComponentData& parent_cd = new_parent.component(ct);
  ComponentData& child_cd = child.component(ct);
  parent_cd.lock_ref = child_cd.lock_ref;
  parent_cd.host_lock_ref = child_cd.host_lock_ref;
  if (child_cd.value.has_value()) {
    const auto split_len = static_cast<std::ptrdiff_t>(new_parent.key.size());
    IndexTensor& value = *child_cd.value;
    parent_cd.value.emplace(value.begin(), value.begin() + split_len);
    value.erase(value.begin(), value.begin() + split_len);
  } else {
    parent_cd.value.reset();
  }
  if (child_cd.host_value) {
    const auto split_len = static_cast<std::ptrdiff_t>(new_parent.key.size());
    auto& value = *child_cd.host_value;
    parent_cd.host_value.emplace(value.begin(), value.begin() + split_len);
    value.erase(value.begin(), value.begin() + split_len);
    auto& lru = tree_core->host_lru_list(ct);
    if (!parent_cd.value && parent_cd.host_lock_ref == 0) {
      if (lru.in_list(&child)) lru.insert_after(&child, &new_parent);
      else lru.insert_mru(&new_parent);
    }
    if (!child_cd.value && child_cd.host_lock_ref == 0 && !lru.in_list(&child))
      lru.insert_mru(&child);
  }
  parent_cd.host_uuid = child_cd.host_uuid;
  child_cd.host_uuid.reset();
  parent_cd.uuid = child_cd.uuid;
  child_cd.uuid.reset();
}

// the SWA slots are freed through the node's full indices (free_swa
// skips full slots without an SWA peer; freeing the SWA value itself would
// release the shared padding slot several times).
std::pair<std::int64_t, std::int64_t> SWAComponent::evict_component(UnifiedTreeNode& node,
                                                                    ComponentFrees& device_frees,
                                                                    HostComponentFrees& host_frees, EvictLayer target) {
  const ComponentType ct = component_type();
  ComponentData& cd = node.component(ct);
  std::int64_t freed = 0;
  if (has_layer(target, EvictLayer::DEVICE) && cd.value.has_value()) {
    const auto& full_value = node.component(BASE_COMPONENT_TYPE).value;
    if (!full_value.has_value()) {
      throw std::logic_error("SWAComponent: SWA value on a node without a full value");
    }
    device_frees[ct].push_back(*full_value);
    freed = static_cast<std::int64_t>(cd.value->size());
    tree_core->component_evictable_size_[index_of(ct)] -= freed;
    cd.value.reset();
  }
  std::int64_t host_freed = 0;
  if (has_layer(target, EvictLayer::HOST) && cd.host_value) {
    host_freed = static_cast<std::int64_t>(cd.host_value->size());
    host_frees[ct].push_back(std::move(*cd.host_value));
    cd.host_value.reset();
  }
  auto& host_lru = tree_core->host_lru_list(ct);
  if (has_layer(target, EvictLayer::HOST) && host_lru.in_list(&node))
    host_lru.remove_node(&node);
  if (target == EvictLayer::DEVICE && !cd.value && cd.host_value && !host_lru.in_list(&node))
    host_lru.insert_mru(&node);
  return {freed, host_freed};
}

// leaf 0 (any eviction deletes the node), internal 1 (between FULL
// and MAMBA: the window needs SWA data along the path).
int SWAComponent::eviction_priority(bool is_leaf) const { return is_leaf ? 0 : 1; }

// (sessions off: the walk starts at the LRU tail).
void SWAComponent::evict_device_start_impl(std::int64_t request_cnt) {
  evict_device_request_cnt_ = request_cnt;
  evict_device_cursor_ = tree_core->lru_list(component_type()).get_lru_no_lock();
}

// an unlocked device leaf is returned for the cache to delete; any
// other node loses its SWA data alone (a tombstone, cascading per eviction
// priority) as one complete step.
DeviceEvictionStep SWAComponent::evict_device_next_node_impl(
    Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  const ComponentType ct = component_type();
  UnifiedLRUList& lru = tree_core->lru_list(ct);
  if (evict_device_cursor_ != nullptr && !lru.in_list(evict_device_cursor_)) {
    evict_device_cursor_ = lru.get_lru_no_lock();
  }
  if (tracker[index_of(ct)] >= evict_device_request_cnt_ || evict_device_cursor_ == nullptr ||
      !lru.in_list(evict_device_cursor_)) {
    return {};
  }
  UnifiedTreeNode* const x = evict_device_cursor_;
  if (!x->component(ct).value.has_value()) {
    throw std::logic_error("SWAComponent: LRU node without an SWA value");
  }
  if (tree_core->evictable_device_leaves.count(x->id) != 0) {
    evict_device_cursor_ = lru.get_prev_no_lock(x);
    return x->id;
  }
  UnifiedTreeNode* const x_next = lru.get_prev_no_lock(x);
  evict_device_cursor_ = x_next;
  const auto& cd = x->component(ct);
  if (tree_core->enable_hicache && tree_core->is_write_back && !cd.host_value &&
      !x->backuped() && x->component(BASE_COMPONENT_TYPE).value && tree_core->has_swa_host_pool) {
    std::int64_t needed = 0;
    for (const auto* source : collect_unbacked_swa_nodes(*x))
      needed += static_cast<std::int64_t>(source->component(ct).value->size());
    if (needed) return InternalStateBackup{x->id, needed};
  }
  tree_core->evict_component_and_detach_lru(x, *this, device_frees, host_frees, EvictLayer::DEVICE,
                                            &tracker);
  tree_core->cascade_evict(x, *this, tracker, device_frees, host_frees);
  evict_device_cursor_ = x_next;
  return {};
}

void SWAComponent::evict_device_end_impl() { evict_device_cursor_ = nullptr; }

// lock the contiguous segment covering the trailing window. Every node
// in [node, boundary] is counted, tombstones included; the boundary node is
// uuid-stamped, so a receipt without a uuid means the segment reached the
// root. Only data-bearing nodes move from evictable to protected.
void SWAComponent::acquire_component_lock(UnifiedTreeNode& node, IncLockRefResult& result,
                                            bool lock_host) {
  const ComponentType ct = component_type();
  auto* root = tree_core->root_node;
  std::int64_t covered = 0;
  std::optional<std::int64_t> swa_uuid;
  auto& lru = lock_host ? tree_core->host_lru_list(ct) : tree_core->lru_list(ct);
  for (auto* cur = &node; cur != root && covered < sliding_window_size_; cur = cur->parent) {
    auto& cd = cur->component(ct);
    auto& ref = lock_host ? cd.host_lock_ref : cd.lock_ref;
    auto& uuid = lock_host ? cd.host_uuid : cd.uuid;
    const bool present = lock_host ? cd.host_value.has_value() : cd.value.has_value();
    if (ref == 0 && present) {
      if (lock_host) {
        if (lru.in_list(cur)) lru.remove_node(cur);
      } else {
        const auto len = static_cast<std::int64_t>(cd.value->size());
        tree_core->component_evictable_size_[index_of(ct)] -= len;
        tree_core->component_protected_size_[index_of(ct)] += len;
      }
    }
    ++ref;
    covered += static_cast<std::int64_t>(cur->key.size());
    if (covered >= sliding_window_size_) {
      if (!uuid) uuid = tree_core->next_component_uuid();
      swa_uuid = uuid;
    }
  }
  if (lock_host) result.component_host_lock_uuids[index_of(ct)].emplace(swa_uuid);
  else result.swa_uuid_for_lock = swa_uuid;
}

void SWAComponent::release_component_lock(UnifiedTreeNode& node,
                                           const DecLockRefParams& params, bool lock_host) {
  const auto ct = component_type();
  const auto boundary = lock_host ? params.component_host_lock_uuids[index_of(ct)].value_or(
                                       std::optional<std::int64_t>{})
                                 : params.swa_uuid_for_lock;
  for (auto* cur = &node; cur != tree_core->root_node; cur = cur->parent) {
    auto& cd = cur->component(ct);
    auto& ref = lock_host ? cd.host_lock_ref : cd.lock_ref;
    const auto uuid = lock_host ? cd.host_uuid : cd.uuid;
    if (ref <= 0) throw std::logic_error("SWA segment lock underflow on node " +
                                        std::to_string(cur->id));
    const bool present = lock_host ? cd.host_value.has_value() : cd.value.has_value();
    if (ref == 1 && present) {
      if (lock_host) {
        auto& lru = tree_core->host_lru_list(ct);
        if (!cd.value && !lru.in_list(cur)) lru.insert_mru(cur);
      } else {
        const auto len = static_cast<std::int64_t>(cd.value->size());
        tree_core->component_evictable_size_[index_of(ct)] += len;
        tree_core->component_protected_size_[index_of(ct)] -= len;
      }
    }
    if (--ref == 0) tree_core->update_evictable_leaf_sets(cur);
    if (boundary && *boundary != 0 && uuid == boundary) break;
  }
}

// early-release the SWA lock along [node, swa_uuid_for_lock] once the
// request's decode position has left the window; an unlocked device leaf
// loses its SWA slots right away.
void SWAComponent::release_window_lock(UnifiedTreeNode& node,
                                       std::optional<std::int64_t> swa_uuid_for_lock,
                                       ComponentFrees& device_frees) {
  HostComponentFrees host_frees;
  const ComponentType ct = component_type();
  UnifiedTreeNode* const root = tree_core->root_node;
  for (UnifiedTreeNode* cur = &node; cur != root; cur = cur->parent) {
    ComponentData& cd = cur->component(ct);
    if (cd.lock_ref <= 0) {
      throw std::logic_error("SWA window release hit lock_ref=0 on node " +
                             std::to_string(cur->id));
    }
    cd.lock_ref -= 1;
    if (cd.lock_ref == 0) {
      tree_core->update_evictable_leaf_sets(cur);
    }
    if (cd.lock_ref == 0 && cd.value.has_value()) {
      const auto value_len = static_cast<std::int64_t>(cd.value->size());
      tree_core->component_protected_size_[index_of(ct)] -= value_len;
      tree_core->component_evictable_size_[index_of(ct)] += value_len;
      if (tree_core->is_device_leaf(cur)) {
        tree_core->evict_component_and_detach_lru(cur, *this, device_frees, host_frees, EvictLayer::DEVICE,
                                                  nullptr);
      }
    }
    if (swa_uuid_for_lock.has_value() && *swa_uuid_for_lock != 0 &&
        cd.uuid == swa_uuid_for_lock) {
      break;
    }
  }
}

// SWA component actions: SWA slots are freed through full indices
// (free_swa_kv), a locked-full recovery re-points the kept full slots at the
// incoming SWA slots and frees the incoming full side alone, and a rebuild
// stores the translated full value.
void SWAComponent::drive_host_eviction(std::int64_t count, Tracker& tracker,
    ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  const auto ct = component_type();
  auto& lru = tree_core->host_lru_list(ct);
  auto* node = lru.get_lru_no_host_lock();
  while (tracker[index_of(ct)] < count && node && lru.in_list(node)) {
    auto* next = lru.get_prev_no_host_lock(node);
    if (tree_core->evictable_host_leaves.contains(node->id)) {
      tree_core->evict_host_leaf(node, tracker, device_frees, host_frees);
    } else {
      if (!node->component(ct).host_value)
        throw std::logic_error("host LRU node has no component value");
      tree_core->evict_component_and_detach_lru(node, *this, device_frees, host_frees,
                                              EvictLayer::HOST, &tracker);
      tree_core->cascade_evict(node, *this, tracker, device_frees, host_frees, EvictLayer::HOST);
    }
    node = next;
  }
}

void SWAComponent::apply_component_action(const CacheAction& action) {
  // A prefetch staging slot goes back through the storage release queue.
  if (const auto* slot = std::get_if<FreeComponentHostSlot>(&action)) {
    for (const auto& host_indices : slot->host_indices) {
      if (host_indices.empty()) continue;
      PoolTransfer transfer;
      transfer.name = pool_name_;
      transfer.host_indices = std::make_shared<const std::vector<std::int64_t>>(host_indices);
      cache_.append_host_mem_release({}, std::span<const PoolTransfer>(&transfer, 1));
    }
    return;
  }
  const UnifiedRadixCache::AllocatorPort& alloc = cache_.allocator_port();
  if (const auto* mapping = std::get_if<RebuildFullToSWAMapping>(&action)) {
    if (mapping->full_indices.size() != mapping->swa_indices.size())
      throw std::logic_error("SWAComponent: load-back mapping chunk count mismatch");
    for (std::size_t i = 0; i < mapping->full_indices.size(); ++i) {
      const auto& f = mapping->full_indices[i];
      const auto& w = mapping->swa_indices[i];
      if (f.size() != w.size())
        throw std::logic_error("SWAComponent: load-back mapping length mismatch");
      alloc.set_full_to_swa_mapping(f, w);
    }
    return;
  }
  if (const auto* slot = std::get_if<FreeComponentDeviceSlot>(&action)) {
    for (const IndexTensor& indices : slot->indices) {
      // Component values are page-aligned copies of a kv row.
      alloc.free_swa_kv(indices);
    }
    return;
  }
  if (const auto* recover = std::get_if<RecoverSWAWithLockedFull>(&action)) {
    IndexTensor swa_value = translate_full_to_swa(recover->incoming_full);
    alloc.set_full_to_swa_mapping(recover->kept_full, swa_value);
    alloc.clear_full_to_swa_mapping(recover->incoming_full);
    alloc.free_full_kv(recover->incoming_full);
    tree_core->set_component_device_value(recover->node_id, component_type(),
                                          std::move(swa_value));
    return;
  }
  if (const auto* rebuild = std::get_if<SWARebuild>(&action)) {
    tree_core->set_component_device_value(rebuild->node_id, component_type(),
                                          translate_full_to_swa(rebuild->source_value));
    return;
  }
  throw std::logic_error("SWAComponent: unhandled ComponentAction");
}

void SWAComponent::release_swa_host(std::span<const std::int64_t> host_indices,
                                    std::vector<CacheAction>& cache_actions) const {
  if (host_indices.empty()) return;
  FreeComponentHostSlot free_slot;
  free_slot.component_type = component_type();
  free_slot.host_indices.emplace_back(host_indices.begin(), host_indices.end());
  cache_actions.emplace_back(std::move(free_slot));
}

void SWAComponent::attach_swa_host_value(UnifiedTreeNode& node,
                                         std::span<const std::int64_t> host_indices) {
  auto& cd = node.component(component_type());
  cd.host_value.emplace(host_indices.begin(), host_indices.end());
  auto& host_lru = tree_core->host_lru_list(component_type());
  if (!cd.value && !host_lru.in_list(&node)) host_lru.insert_mru(&node);
  tree_core->update_evictable_leaf_sets(&node);
  if (node.parent) tree_core->update_evictable_leaf_sets(node.parent);
}

// Fill the prefetched window onto the leaf->anchor path. All-or-nothing: the
// loaded page count is the cross-rank MIN, so a short window is dropped whole
// (the tree stays identical across ranks). The buffer covers
// [loaded_start, total_len); tombstones in it are split at the buffer edge and
// filled, other slices are released.
void SWAComponent::commit_prefetch(UnifiedTreeNode& anchor, std::span<const PoolTransfer> transfers,
                                   std::vector<CacheAction>& cache_actions,
                                   const PrefetchCommitArgs& prefetch) {
  if (transfers.empty()) return;
  const auto page = tree_core->page_size;
  const auto& staged = transfers.front().host_indices;
  const std::span<const std::int64_t> host_indices =
      staged ? std::span<const std::int64_t>(*staged) : std::span<const std::int64_t>{};
  const auto window_require_pages = static_cast<std::int64_t>(host_indices.size()) / page;
  std::int64_t loaded_pages = 0;
  if (const auto* storage = prefetch.pool_storage_result) {
    const auto hit = storage->extra_pool_hit_pages.find(pool_name_);
    if (hit != storage->extra_pool_hit_pages.end()) loaded_pages = hit->second;
  }
  const auto* insert_result = prefetch.insert_result;
  UnifiedTreeNode* target = insert_result && insert_result->inserted_host_node
                                ? tree_core->node_by_id(*insert_result->inserted_host_node)
                                : nullptr;
  if (!target || window_require_pages == 0 || loaded_pages < window_require_pages) {
    release_swa_host(host_indices, cache_actions);
    return;
  }
  const auto loaded_start = insert_result->total_len - window_require_pages * page;
  auto pos = insert_result->total_len;
  UnifiedTreeNode* cur = target;
  while (cur != &anchor && pos > loaded_start) {
    const auto node_start = pos - static_cast<std::int64_t>(cur->key.size());
    const auto fill_start = std::max(node_start, loaded_start);
    const auto fill_len = pos - fill_start;
    const auto slice = host_indices.subspan(static_cast<std::size_t>(fill_start - loaded_start),
                                            static_cast<std::size_t>(fill_len));
    if (!cur->component(component_type()).host_value && fill_len > 0) {
      // Tombstone: split off the in-buffer tail if needed (`cur` stays the
      // deeper part), then fill.
      if (fill_start > node_start)
        tree_core->split_node(cur, static_cast<std::size_t>(fill_start - node_start), &cache_actions);
      attach_swa_host_value(*cur, slice);
    } else {
      release_swa_host(slice, cache_actions);
    }
    pos = node_start;
    cur = cur->parent;
  }
  // The buffer prefix that fell outside the anchor->leaf path.
  if (pos > loaded_start)
    release_swa_host(host_indices.first(static_cast<std::size_t>(pos - loaded_start)), cache_actions);
}

// Mapping updates remain actions.
void SWAComponent::commit_hicache_transfer(UnifiedTreeNode& node, CacheTransferPhase phase,
    std::span<const PoolTransfer> transfers, std::vector<CacheAction>& actions,
    const PrefetchCommitArgs& prefetch) {
  if (phase == CacheTransferPhase::PREFETCH) {
    commit_prefetch(node, transfers, actions, prefetch);
    return;
  }
  if (phase == CacheTransferPhase::BACKUP_STORAGE) return;
  if (phase == CacheTransferPhase::BACKUP_HOST) {
    if (transfers.empty() || !transfers.front().host_indices) return;
    const auto& transfer = transfers.front();
    auto nodes = transfer.nodes_to_load.value_or(std::vector<RadixNodeId>{});
    if (nodes.empty()) nodes.push_back(node.id);
    std::size_t offset = 0;
    for (auto id : nodes) {
      auto& cd = tree_core->node_by_id(id)->component(component_type());
      if (!cd.value || cd.host_value)
        throw std::logic_error("HiCache: SWA backup requires unbacked device slots");
      const auto size = cd.value->size();
      if (offset > transfer.host_indices->size() || size > transfer.host_indices->size() - offset)
        throw std::logic_error("HiCache: SWA backup host slots too short");
      cd.host_value.emplace(transfer.host_indices->begin() + offset,
                            transfer.host_indices->begin() + offset + size);
      offset += size;
    }
    if (offset != transfer.host_indices->size())
      throw std::logic_error("HiCache: SWA backup host slot count mismatch");
    return;
  }
  if (transfers.empty() || !transfers.front().device_indices)
    throw std::logic_error("HiCache: SWA load-back requires device slots");
  const auto& transfer = transfers.front();
  const auto indices = copy_device_indices(*transfer.device_indices);
  RebuildFullToSWAMapping mapping;
  mapping.component_type = component_type();
  std::size_t offset = 0;
  if (transfer.nodes_to_load) for (auto id : *transfer.nodes_to_load) {
    auto* target = tree_core->node_by_id(id);
    const auto& host = target->component(component_type()).host_value;
    const auto& full = target->component(BASE_COMPONENT_TYPE).value;
    if (!host || offset > indices.size() || host->size() > indices.size() - offset)
      throw std::logic_error("HiCache: SWA load-back host/device length mismatch");
    IndexTensor chunk(indices.begin() + offset, indices.begin() + offset + host->size());
    tree_core->set_component_device_value(id, component_type(), chunk);
    if (!full || full->size() != host->size())
      throw std::logic_error("HiCache: SWA load-back requires matching FULL slots");
    mapping.full_indices.push_back(*full);
    mapping.swa_indices.push_back(std::move(chunk));
    offset += host->size();
  }
  if (!transfer.host_indices || offset != transfer.host_indices->size())
    throw std::logic_error("HiCache: SWA load-back host slot count mismatch");
  if (!mapping.full_indices.empty()) actions.emplace_back(std::move(mapping));
}

}  // namespace qvac_grid::unified_cache
