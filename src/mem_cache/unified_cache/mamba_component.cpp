#include "qvac_grid/mem_cache/unified_cache/mamba_component.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>

#include "qvac_grid/mem_cache/hicache_storage.h"
#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"

namespace qvac_grid::unified_cache {

MambaComponent::MambaComponent(UnifiedRadixCache& cache, const CacheInitParams& params)
    : TreeComponent(ComponentType::MAMBA, cache, params),
      host_only_checkpoint_(params.host_only_mamba_checkpoint),
      mamba_cache_chunk_size_(params.mamba_cache_chunk_size),
      mamba_checkpoint_grid_(0),
      mamba_max_states_per_path_(params.mamba_max_states_per_path) {
  if (mamba_max_states_per_path_ != -1 && mamba_max_states_per_path_ < 1)
    throw std::invalid_argument("Mamba path state cap must be -1 or positive");
  if (params.page_size <= 0 || params.mamba_cache_chunk_size <= 0) {
    throw std::invalid_argument(
        "MambaComponent: page_size and mamba_cache_chunk_size must be positive");
  }
  // lcm(checkpoint_interval, page_size).
  mamba_checkpoint_grid_ = std::lcm(mamba_cache_chunk_size_, params.page_size);
}

// A match consumes only best_match_node's state, so MATCH_END refreshes that
// node alone; new leaf states enter the LRU in commit_insert_component_data,
// so WALKDOWN and INSERT_END are no-ops.
void MambaComponent::refresh_lru(LRURefreshPhase phase, UnifiedTreeNode& node,
                                 UnifiedTreeNode& /*root_node*/) {
  const ComponentType ct = component_type();
  switch (phase) {
    case LRURefreshPhase::WALKDOWN:
      return;
    case LRURefreshPhase::MATCH_END:
      if (node.component(ct).value.has_value()) {
        tree_core->lru_list(ct).reset_node_mru(&node);
      }
      return;
    case LRURefreshPhase::INSERT_END:
      return;
  }
  throw std::invalid_argument("MambaComponent: unknown LRURefreshPhase");
}

// Host-only checkpoints also cover device prefixes.
MatchValidator MambaComponent::create_match_validator(bool match_device_only) {
  const bool accept_host = !match_device_only || host_only_checkpoint_;
  return [accept_host](const UnifiedTreeNode& node) {
    const auto& cd = node.component(ComponentType::MAMBA);
    return cd.value.has_value() || (accept_host && cd.host_value.has_value());
  };
}

// A newly attached state needs its own host copy even when FULL KV on this
// node was already backed up.
bool MambaComponent::needs_incremental_backup(const UnifiedTreeNode& node) const {
  const auto& data = node.component(component_type());
  return data.value.has_value() && !data.host_value.has_value();
}

PrepareLoadBackResult MambaComponent::prepare_load_back(RadixNodeId id,
                                                       HybridCacheRequest* req) {
  if (!req || req->mamba >= 0) return {};
  const auto* node = tree_core->find_node(id);
  if (!node) throw std::invalid_argument("Mamba load-back anchor is missing");
  const auto& data = node->component(component_type());
  if (data.value || !data.host_value) return {};
  const auto& take = cache_.allocator_port().take_mamba;
  if (!take) throw std::logic_error("Mamba load-back requires the state allocator binding");
  auto slot = take();
  if (!slot) {
    cache_.evict_for_alloc(KVDemand{.state_slots = 1});
    slot = take();
  }
  if (!slot) throw std::runtime_error("Cannot alloc mamba for load_back");
  req->mamba = *slot;
  return {*slot};
}

void MambaComponent::finalize_load_back(HybridCacheRequest* req,
    const PrepareLoadBackResult& prep, bool success) {
  // Match-time COW is deferred until prepare_extend. A successful host
  // restore has already seeded the working slot; do not overwrite it with
  // the shorter device checkpoint (or clear it) before the forward.
  if (success && req && req->mamba_host_hit_length > 0) {
    req->cow_src.reset();
    req->needs_clear = false;
  }
  if (!success && prep.allocated_mamba_slot) {
    cache_.allocator_port().free_mamba(*prep.allocated_mamba_slot);
    req->mamba = -1;
  }
}

PreparePrefetchResult MambaComponent::prepare_prefetch(RadixNodeId, std::int64_t) {
  return PreparePrefetchResult{1};
}

HostIndices MambaComponent::alloc_prefetch_staging(std::int64_t num_tokens) {
  auto& group = *cache_.host_pool_group();
  auto host_indices = group.alloc(num_tokens, host_pool_name());
  if (!host_indices) {
    cache_.evict_host(num_tokens, component_type());
    host_indices = group.alloc(num_tokens, host_pool_name());
  }
  return host_indices;
}

std::vector<PoolTransfer> MambaComponent::build_hicache_transfers(
    const UnifiedTreeNode& node, CacheTransferPhase phase,
    std::optional<std::int32_t> mamba_pool_idx, const PrefetchTransferArgs& prefetch) const {
  const auto& cd = node.component(component_type());
  if (phase == CacheTransferPhase::BACKUP_HOST) {
    if (!cd.value) return {};
    PoolTransfer transfer;
    transfer.name = "mamba";
    transfer.device_indices = std::make_shared<const std::vector<std::int64_t>>(
        cd.value->begin(), cd.value->end());
    return {std::move(transfer)};
  }
  // BACKUP_STORAGE: the node's state is one trailing page keyed by the node's
  // last page hash.
  if (phase == CacheTransferPhase::BACKUP_STORAGE) {
    if (!cd.host_value || !node.hash_value || node.hash_value->empty()) return {};
    PoolTransfer transfer;
    transfer.name = "mamba";
    transfer.host_indices = std::make_shared<const std::vector<std::int64_t>>(*cd.host_value);
    transfer.keys = std::vector<std::string>{node.hash_value->back()};
    transfer.hit_policy = PoolHitPolicy::TrailingPages;
    return {std::move(transfer)};
  }
  // PREFETCH: staging is allocated once the hit is known; the placeholder key
  // carries the single trailing page this pool loads.
  if (phase == CacheTransferPhase::PREFETCH) {
    if (prefetch.staging_tokens == 0) return {};
    PoolTransfer transfer;
    transfer.name = "mamba";
    transfer.keys = std::vector<std::string>{"__placeholder__"};
    transfer.hit_policy = PoolHitPolicy::TrailingPages;
    return {std::move(transfer)};
  }
  if (cd.value || !cd.host_value) return {};
  auto host = std::make_shared<const std::vector<std::int64_t>>(*cd.host_value);
  std::vector<PoolTransfer> transfers;
  if (!host_only_checkpoint_) {
    PoolTransfer transfer;
    transfer.name = "mamba";
    transfer.host_indices = host;
    transfer.nodes_to_load = std::vector<RadixNodeId>{node.id};
    transfers.push_back(std::move(transfer));
  }
  if (mamba_pool_idx) {
    PoolTransfer transfer;
    transfer.name = "mamba";
    transfer.host_indices = std::move(host);
    transfer.device_indices = std::make_shared<const std::vector<std::int64_t>>(
        std::initializer_list<std::int64_t>{*mamba_pool_idx});
    transfers.push_back(std::move(transfer));
  }
  return transfers;
}

// The branching point is the last checkpoint-grid position within the FULL hit
// beyond the reusable state (host_hit_length is 0 without HiCache, as is the
// host-only load-back marker).
void MambaComponent::finalize_match_result_in_tree_core(
    TreeMatchResult& result, const MatchPrefixParams& /*params*/,
    const std::vector<const IndexTensor*>& /*value_chunks*/, std::size_t /*best_value_len*/) {
  const auto& cd = result.best_match_node->component(component_type());
  if (!cd.value && cd.host_value)
    result.mamba_host_hit_length = std::max<std::int64_t>(result.mamba_host_hit_length, 1);
  const std::int64_t mamba_boundary_len =
      static_cast<std::int64_t>(result.device_indices.size()) + result.host_hit_length;
  const std::int64_t aligned_seqlen =
      (result.full_kv_hit_length / mamba_checkpoint_grid_) * mamba_checkpoint_grid_;
  if (aligned_seqlen > mamba_boundary_len) {
    result.mamba_branching_seqlen = aligned_seqlen;
  } else {
    result.mamba_branching_seqlen.reset();
  }
}

// With cow_mamba=False no slot is allocated here; the matched device state
// (the copy-on-write source) is returned for the caller's copy.
void MambaComponent::finalize_match_result_in_cache(const MatchPrefixParams& /*params*/,
                                                    UnifiedMatchResult& result) {
  const auto& src_index =
      tree_core->get_component_device_value(result.best_match_node, component_type());
  if (src_index.has_value() && !src_index->empty()) {
    result.mamba_value = src_index->front();
  } else {
    result.mamba_value.reset();
  }
}

void MambaComponent::commit_insert_component_data(UnifiedTreeNode& node, bool is_new_leaf,
                                                  const InsertParams& params,
                                                  UnifiedInsertResult& result,
                                                  std::vector<CacheAction>& cache_actions) {
  const ComponentType ct = component_type();
  if (!params.mamba_value.has_value()) {
    throw std::logic_error("MambaComponent: insert without a mamba_value");
  }
  if (is_new_leaf) {
    node.component(ct).value = IndexTensor{*params.mamba_value};
    tree_core->lru_list(ct).insert_mru(&node);
    tree_core->component_evictable_size_[index_of(ct)] += 1;  // one mamba state
    if (mamba_max_states_per_path_ > 0)
      cache_actions.emplace_back(MambaEvictExcessPathStates{node.id});
    return;
  }
  if (!node.component(ct).value.has_value()) {
    tree_core->set_component_device_value(node.id, ct, IndexTensor{*params.mamba_value});
    node.last_access_time = tree_core->get_and_increase_time_counter();
    if (mamba_max_states_per_path_ > 0)
      cache_actions.emplace_back(MambaEvictExcessPathStates{node.id});
    return;
  }
  tree_core->lru_list(ct).reset_node_mru(&node);
  node.last_access_time = tree_core->get_and_increase_time_counter();
  result.mamba_exist = true;
}

ComponentFrees MambaComponent::evict_excess_path_states(RadixNodeId tail_id) {
  ComponentFrees frees{};
  HostComponentFrees host_frees;
  if (mamba_max_states_per_path_ < 0) return frees;
  auto* tail = tree_core->node_by_id(tail_id);
  std::vector<UnifiedTreeNode*> holders;
  const auto ct = component_type();
  for (auto* node = tail; node && node != tree_core->root_node; node = node->parent)
    if (node->component(ct).value) holders.push_back(node);
  auto excess = static_cast<std::int64_t>(holders.size()) - mamba_max_states_per_path_;
  Tracker tracker{};
  for (auto it = holders.rbegin(); it != holders.rend(); ++it) {
    auto* node = *it;
    if (excess <= 0 || node == tail) break;
    if (node->component(ct).lock_ref > 0 || node->children.size() != 1 ||
        tree_core->evictable_device_leaves.contains(node->id)) continue;
    tree_core->evict_component_and_detach_lru(node, *this, frees, host_frees, EvictLayer::DEVICE, &tracker);
    tree_core->cascade_evict(node, *this, tracker, frees, host_frees);
    --excess;
  }
  return frees;
}

// Mamba data stays on the original (deeper) node; the new prefix node is a
// tombstone with no lock.
void MambaComponent::redistribute_on_node_split(UnifiedTreeNode& new_parent,
                                                UnifiedTreeNode& /*child*/) {
  ComponentData& cd = new_parent.component(component_type());
  cd.value.reset();
  cd.lock_ref = 0;
  cd.host_value.reset();
  cd.host_lock_ref = 0;
}

std::pair<std::int64_t, std::int64_t> MambaComponent::evict_component(
    UnifiedTreeNode& node, ComponentFrees& device_frees, HostComponentFrees& host_frees, EvictLayer target) {
  const ComponentType ct = component_type();
  ComponentData& cd = node.component(ct);
  std::int64_t freed = 0;
  if (has_layer(target, EvictLayer::DEVICE) && cd.value.has_value()) {
    freed = static_cast<std::int64_t>(cd.value->size());
    device_frees[ct].push_back(std::move(*cd.value));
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

// Sessions are off: the walk starts at the LRU tail.
void MambaComponent::evict_device_start_impl(std::int64_t request_cnt) {
  evict_device_request_cnt_ = request_cnt;
  evict_device_cursor_ = tree_core->lru_list(component_type()).get_lru_no_lock();
}

// An unlocked device leaf is returned for the cache to delete; any other node
// loses its mamba state alone (a tombstone, cascading per eviction priority)
// as one complete step.
DeviceEvictionStep MambaComponent::evict_device_next_node_impl(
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
    throw std::logic_error("MambaComponent: LRU node without a mamba value");
  }
  if (tree_core->evictable_device_leaves.count(x->id) != 0) {
    evict_device_cursor_ = lru.get_prev_no_lock(x);
    return x->id;
  }
  UnifiedTreeNode* const x_next = lru.get_prev_no_lock(x);
  evict_device_cursor_ = x_next;
  const auto& cd = x->component(ct);
  if (tree_core->enable_hicache && tree_core->is_write_back && !cd.host_value &&
      !x->backuped() && x->component(BASE_COMPONENT_TYPE).value) {
    return InternalStateBackup{x->id, 1};
  }
  tree_core->evict_component_and_detach_lru(x, *this, device_frees, host_frees, EvictLayer::DEVICE,
                                            &tracker);
  tree_core->cascade_evict(x, *this, tracker, device_frees, host_frees);
  evict_device_cursor_ = x_next;
  return {};
}

void MambaComponent::evict_device_end_impl() { evict_device_cursor_ = nullptr; }

// Single-node lock, counted on tombstones too; the ledger tracks only
// data-bearing nodes.
void MambaComponent::acquire_component_lock(UnifiedTreeNode& node,
                                            IncLockRefResult& /*result*/, bool lock_host) {
  if (&node == tree_core->root_node) {
    return;
  }
  const ComponentType ct = component_type();
  ComponentData& cd = node.component(ct);
  if (lock_host) {
    auto& lru = tree_core->host_lru_list(ct);
    if (cd.host_lock_ref == 0 && cd.host_value && lru.in_list(&node))
      lru.remove_node(&node);
    ++cd.host_lock_ref;
    return;
  }
  if (cd.lock_ref == 0 && cd.value.has_value()) {
    const auto vlen = static_cast<std::int64_t>(cd.value->size());
    tree_core->component_evictable_size_[index_of(ct)] -= vlen;
    tree_core->component_protected_size_[index_of(ct)] += vlen;
  }
  cd.lock_ref += 1;
}

void MambaComponent::release_component_lock(UnifiedTreeNode& node,
                                            const DecLockRefParams& /*params*/, bool lock_host) {
  if (&node == tree_core->root_node) {
    return;
  }
  const ComponentType ct = component_type();
  ComponentData& cd = node.component(ct);
  if (lock_host) {
    if (cd.host_lock_ref <= 0) throw std::logic_error("Mamba host lock underflow");
    if (--cd.host_lock_ref == 0) {
      auto& lru = tree_core->host_lru_list(ct);
      if (!cd.value && cd.host_value && !lru.in_list(&node)) lru.insert_mru(&node);
      tree_core->update_evictable_leaf_sets(&node);
    }
    return;
  }
  if (cd.lock_ref <= 0) {
    throw std::logic_error("Mamba release hit lock_ref=0 on node " + std::to_string(node.id));
  }
  if (cd.lock_ref == 1 && cd.value.has_value()) {
    const auto vlen = static_cast<std::int64_t>(cd.value->size());
    tree_core->component_evictable_size_[index_of(ct)] += vlen;
    tree_core->component_protected_size_[index_of(ct)] -= vlen;
  }
  cd.lock_ref -= 1;
  if (cd.lock_ref == 0) {
    tree_core->update_evictable_leaf_sets(&node);
  }
}

// Mamba values are freed one state slot per call.
void MambaComponent::drive_host_eviction(std::int64_t count, Tracker& tracker,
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

void MambaComponent::apply_component_action(const CacheAction& action) {
  // A host slot goes back through the storage release queue.
  if (const auto* slot = std::get_if<FreeComponentHostSlot>(&action)) {
    for (const auto& host_indices : slot->host_indices) {
      if (host_indices.empty()) continue;
      PoolTransfer transfer;
      transfer.name = host_pool_name();
      transfer.host_indices = std::make_shared<const std::vector<std::int64_t>>(host_indices);
      cache_.append_host_mem_release({}, std::span<const PoolTransfer>(&transfer, 1));
    }
    return;
  }
  if (const auto* slot = std::get_if<FreeComponentDeviceSlot>(&action)) {
    const auto& free_mamba = cache_.allocator_port().free_mamba;
    for (const IndexTensor& indices : slot->indices) {
      for (const std::int32_t index : indices) {
        if (free_mamba) {
          free_mamba(index);
        }
      }
    }
    return;
  }
  throw std::logic_error("MambaComponent: unhandled ComponentAction");
}

// A request-only state copy does not become tree-owned; the first transfer
// alone materializes a node.
void MambaComponent::commit_hicache_transfer(UnifiedTreeNode& node, CacheTransferPhase phase,
    std::span<const PoolTransfer> transfers, std::vector<CacheAction>& cache_actions,
    const PrefetchCommitArgs& prefetch) {
  if (phase == CacheTransferPhase::BACKUP_HOST) {
    auto& cd = node.component(component_type());
    if (!transfers.empty() && transfers.front().host_indices && !cd.host_value)
      cd.host_value = *transfers.front().host_indices;
  } else if (phase == CacheTransferPhase::PREFETCH) {
    // PREFETCH: the fetched state lands on the node insert_host grafted;
    // otherwise its staging slot is released.
    if (transfers.empty()) return;
    const auto& host_indices = transfers.front().host_indices;
    bool loaded = false;
    if (const auto* storage = prefetch.pool_storage_result) {
      const auto hit = storage->extra_pool_hit_pages.find(host_pool_name());
      loaded = hit != storage->extra_pool_hit_pages.end() && hit->second >= 1;
    }
    auto* insert_result = prefetch.insert_result;
    UnifiedTreeNode* target = insert_result && insert_result->inserted_host_node
                                  ? tree_core->node_by_id(*insert_result->inserted_host_node)
                                  : nullptr;
    if (!host_indices || !target || !loaded || target->component(component_type()).host_value) {
      FreeComponentHostSlot free_slot;
      free_slot.component_type = component_type();
      free_slot.host_indices.emplace_back(host_indices ? *host_indices : std::vector<std::int64_t>{});
      cache_actions.emplace_back(std::move(free_slot));
      if (insert_result) insert_result->mamba_exist = true;
      return;
    }
    auto& cd = target->component(component_type());
    cd.host_value = *host_indices;
    if (!cd.value) {
      auto& host_lru = tree_core->host_lru_list(component_type());
      if (!host_lru.in_list(target)) host_lru.insert_mru(target);
    }
    if (insert_result) insert_result->mamba_exist = false;
  } else if (!transfers.empty() && !host_only_checkpoint_ && transfers.front().device_indices) {
    tree_core->set_component_device_value(node.id, component_type(),
        copy_device_indices(*transfers.front().device_indices));
  }
}

}  // namespace qvac_grid::unified_cache
