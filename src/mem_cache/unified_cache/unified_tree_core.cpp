#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/storage_hash.h"
#include "qvac_grid/mem_cache/unified_cache/mamba_component.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>

namespace qvac_grid::unified_cache {

bool ChildKey::operator<(const ChildKey& other) const {
  return std::tie(has_extra, extra, page) < std::tie(other.has_extra, other.extra, other.page);
}

// ==== UnifiedLRUList ====

// __init__: head and tail sentinels (no session partition). The
// sentinels are not tree nodes and take no time-counter ticks.
UnifiedLRUList::UnifiedLRUList(ComponentType component_type, bool use_host_ptr)
    : component_type_(component_type),
      pt_(index_of(component_type) + (use_host_ptr ? kNumComponentTypes : 0)),
      head_(std::make_unique<UnifiedTreeNode>()),
      tail_(std::make_unique<UnifiedTreeNode>()) {
  head_->lru_next[pt_] = tail_.get();
  tail_->lru_prev[pt_] = head_.get();
}

UnifiedLRUList::~UnifiedLRUList() = default;

void UnifiedLRUList::add_node_after(UnifiedTreeNode* prev_node, UnifiedTreeNode* new_node) {
  new_node->lru_prev[pt_] = prev_node;
  new_node->lru_next[pt_] = prev_node->lru_next[pt_];
  prev_node->lru_next[pt_]->lru_prev[pt_] = new_node;
  prev_node->lru_next[pt_] = new_node;
}

void UnifiedLRUList::unlink(UnifiedTreeNode* node) {
  node->lru_prev[pt_]->lru_next[pt_] = node->lru_next[pt_];
  node->lru_next[pt_]->lru_prev[pt_] = node->lru_prev[pt_];
  node->lru_prev[pt_] = nullptr;
  node->lru_next[pt_] = nullptr;
}

void UnifiedLRUList::require_in_list(const UnifiedTreeNode* node) const {
  if (!in_list(node)) {
    throw std::logic_error(std::string("UnifiedLRUList: node not in the ") +
                           to_string(component_type_) + " LRU");
  }
}

// After the head (there is no session partition).
void UnifiedLRUList::insert_mru(UnifiedTreeNode* node) {
  if (node->in_lru[pt_]) {
    throw std::logic_error(std::string("UnifiedLRUList: node already in the ") +
                           to_string(component_type_) + " LRU");
  }
  node->in_lru[pt_] = true;
  add_node_after(head_.get(), node);
}

// A split inherits its suffix's recency.
void UnifiedLRUList::insert_after(UnifiedTreeNode* previous, UnifiedTreeNode* node) {
  require_in_list(previous);
  if (in_list(node)) {
    throw std::logic_error(std::string("UnifiedLRUList: node already in the ") +
                           to_string(component_type_) + " LRU");
  }
  node->in_lru[pt_] = true;
  add_node_after(previous, node);
}

// remove_node.
void UnifiedLRUList::remove_node(UnifiedTreeNode* node) {
  require_in_list(node);
  node->in_lru[pt_] = false;
  unlink(node);
}

// reset_node_mru.
void UnifiedLRUList::reset_node_mru(UnifiedTreeNode* node) {
  require_in_list(node);
  unlink(node);
  add_node_after(head_.get(), node);
}

// get_prev_no_lock: the head sentinel (lock_ref 0) ends the walk.
UnifiedTreeNode* UnifiedLRUList::get_prev_no_lock(UnifiedTreeNode* node, bool check_id) const {
  if (check_id) {
    require_in_list(node);
  }
  UnifiedTreeNode* x = node->lru_prev[pt_];
  while (x->component(component_type_).lock_ref > 0) {
    x = x->lru_prev[pt_];
  }
  return x == head_.get() ? nullptr : x;
}

// get_lru_no_lock.
UnifiedTreeNode* UnifiedLRUList::get_lru_no_lock() const {
  return get_prev_no_lock(tail_.get(), /*check_id=*/false);
}

UnifiedTreeNode* UnifiedLRUList::get_prev_no_host_lock(UnifiedTreeNode* node,
                                                       bool check_id) const {
  if (check_id) require_in_list(node);
  auto* x = node->lru_prev[pt_];
  while (x->component(component_type_).host_lock_ref > 0) x = x->lru_prev[pt_];
  return x == head_.get() ? nullptr : x;
}

UnifiedTreeNode* UnifiedLRUList::get_lru_no_host_lock() const {
  return get_prev_no_host_lock(tail_.get(), false);
}

std::vector<RadixNodeId> UnifiedLRUList::mru_order() const {
  std::vector<RadixNodeId> order;
  for (const UnifiedTreeNode* x = head_->lru_next[pt_]; x != tail_.get(); x = x->lru_next[pt_]) {
    order.push_back(x->id);
  }
  return order;
}

// ==== UnifiedTreeCore ====

// __init__: the cache builds the components; the tree attaches itself
// as their tree_core.
UnifiedTreeCore::UnifiedTreeCore(const CacheInitParams& params,
                                 std::vector<TreeComponent*> components)
    : page_size(params.page_size), components_(std::move(components)) {
  if (page_size <= 0) {
    throw std::invalid_argument("UnifiedTreeCore: page_size must be positive");
  }
  if (components_.empty()) {
    throw std::invalid_argument("UnifiedTreeCore: no components");
  }
  for (TreeComponent* component : components_) {
    if (component == nullptr) {
      throw std::invalid_argument("UnifiedTreeCore: null component");
    }
    const ComponentType ct = component->component_type();
    if (components_by_type_[index_of(ct)] != nullptr) {
      throw std::invalid_argument(std::string("UnifiedTreeCore: duplicate ") +
                                  to_string(ct) + " component");
    }
    components_by_type_[index_of(ct)] = component;
    component_types_.push_back(ct);
    component->tree_core = this;
  }
  if (components_by_type_[index_of(BASE_COMPONENT_TYPE)] == nullptr) {
    throw std::invalid_argument("UnifiedTreeCore: the base (full) component is required");
  }
  reset();
}

UnifiedTreeCore::~UnifiedTreeCore() = default;

// reset. Of the nodes it creates only the root ticks the counter.
void UnifiedTreeCore::reset() {
  node_arena_.clear();
  retired_nodes_.clear();
  ongoing_insert_walk_state_.reset();
  root_node = new_node();
  root_node->component(BASE_COMPONENT_TYPE).value = IndexTensor{};  // value = []
  root_node->hash_value.emplace();
  for (const ComponentType ct : component_types_) {
    root_node->component(ct).lock_ref = 1;
  }
  component_evictable_size_.fill(0);
  component_protected_size_.fill(0);
  for (const ComponentType ct : component_types_) {
    lru_lists_[index_of(ct)] = std::make_unique<UnifiedLRUList>(ct);
    host_lru_lists_[index_of(ct)] = std::make_unique<UnifiedLRUList>(ct, true);
  }
  evictable_device_leaves.clear();
  evictable_host_leaves.clear();
  duplicate_positions_.clear();
  full_host_duplicates_.clear();
  write_back_duplicate_reclaim_digest = 0;
  pending_internal_evictions_.clear();
  write_back_queued_count_ = 0;
}

// node_by_id.
UnifiedTreeNode* UnifiedTreeCore::node_by_id(RadixNodeId node_id) const {
  const auto it = node_arena_.find(node_id);
  if (it == node_arena_.end()) {
    throw std::out_of_range("UnifiedTreeCore: unknown node id " + std::to_string(node_id));
  }
  return it->second.get();
}

UnifiedTreeNode* UnifiedTreeCore::find_node(RadixNodeId node_id) const noexcept {
  const auto it = node_arena_.find(node_id);
  return it == node_arena_.end() ? nullptr : it->second.get();
}

std::optional<std::string> UnifiedTreeNode::get_last_hash_value() const {
  if (!hash_value || hash_value->empty()) return std::nullopt;
  return hash_value->back();
}

std::vector<std::string> UnifiedTreeNode::get_prefix_hash_values(const UnifiedTreeNode* node) {
  std::vector<const std::vector<std::string>*> chunks;
  for (; node != nullptr && node->hash_value; node = node->parent) chunks.push_back(&*node->hash_value);
  std::vector<std::string> values;
  for (auto it = chunks.rbegin(); it != chunks.rend(); ++it)
    values.insert(values.end(), (*it)->begin(), (*it)->end());
  return values;
}

namespace {
// Chain from the parent's last page, else seed with the key's namespace
// (cache_salt is not used).
std::vector<std::string> compute_node_hash_values(const UnifiedTreeNode& node,
                                                  std::int64_t page_size) {
  std::optional<std::string> parent_hash;
  if (node.parent != nullptr && node.parent->hash_value && !node.parent->key.empty() &&
      !node.parent->hash_value->empty())
    parent_hash = node.parent->hash_value->back();
  const auto extra_key = node.has_extra ? std::optional<std::string_view>(node.extra) : std::nullopt;
  return mem_cache::get_storage_hash_str(
      node.key, extra_key, std::nullopt,
      parent_hash ? std::optional<std::string_view>(*parent_hash) : std::nullopt,
      static_cast<std::size_t>(page_size));
}
}  // namespace

std::optional<std::string> UnifiedTreeCore::get_last_hash_value(RadixNodeId node_id) const {
  return node_by_id(node_id)->get_last_hash_value();
}

std::vector<std::string> UnifiedTreeCore::get_prefix_hash_values(RadixNodeId node_id) const {
  const UnifiedTreeNode* node = node_by_id(node_id);
  return UnifiedTreeNode::get_prefix_hash_values(node->parent);
}

std::vector<std::string> UnifiedTreeCore::get_hash_values(RadixNodeId node_id) const {
  const auto& values = node_by_id(node_id)->hash_value;
  return values ? *values : std::vector<std::string>{};
}

// backfill_missing_hash_values: parents are hashed before children.
std::int64_t UnifiedTreeCore::backfill_missing_hash_values() {
  std::int64_t filled = 0;
  std::vector<UnifiedTreeNode*> stack{root_node};
  while (!stack.empty()) {
    UnifiedTreeNode* node = stack.back();
    stack.pop_back();
    if (node != root_node && !node->hash_value) {
      node->hash_value = compute_node_hash_values(*node, page_size);
      ++filled;
    }
    for (const auto& [_, child] : node->children) stack.push_back(child);
  }
  return filled;
}

// last_access_time and creation_time each consume one counter tick.
UnifiedTreeNode* UnifiedTreeCore::new_node() {
  auto node = std::make_unique<UnifiedTreeNode>();
  node->id = next_node_id_++;
  node->last_access_time = get_and_increase_time_counter();
  node->creation_time = get_and_increase_time_counter();
  UnifiedTreeNode* raw = node.get();
  node_arena_.emplace(raw->id, std::move(node));
  return raw;
}

// The node leaves the arena; it is destroyed when the eviction walk ends
// (retired_nodes_).
void UnifiedTreeCore::unregister_node(UnifiedTreeNode* node) {
  const auto it = node_arena_.find(node->id);
  if (it == node_arena_.end()) {
    return;
  }
  retired_nodes_.push_back(std::move(it->second));
  node_arena_.erase(it);
}

// The page of tokens at `offset`, as (extra_key, page) when the key has an
// extra_key.
ChildKey UnifiedTreeCore::child_key(const UnifiedTreeNode* node, std::size_t offset) const {
  return query_child_key(node->extra, node->has_extra, node->key, offset);
}

ChildKey UnifiedTreeCore::query_child_key(std::string_view extra, bool has_extra,
                                          std::span<const std::int64_t> key,
                                          std::size_t offset) const {
  const auto page = static_cast<std::size_t>(page_size);
  if (offset + page > key.size()) {
    throw std::logic_error("UnifiedTreeCore: child key past the key end");
  }
  ChildKey result;
  result.has_extra = has_extra;
  if (has_extra) {
    result.extra = std::string(extra);
  }
  result.page.assign(key.begin() + static_cast<std::ptrdiff_t>(offset),
                     key.begin() + static_cast<std::ptrdiff_t>(offset + page));
  return result;
}

// Tokens shared with `node_key`, floored to whole pages.
std::size_t UnifiedTreeCore::match_len(const std::vector<std::int64_t>& node_key,
                                       std::span<const std::int64_t> key, std::size_t offset,
                                       std::size_t key_len) const {
  std::size_t matched = 0;
  const std::size_t limit = std::min(node_key.size(), key_len - offset);
  while (matched < limit && node_key[matched] == key[offset + matched]) {
    ++matched;
  }
  const auto page = static_cast<std::size_t>(page_size);
  return matched / page * page;
}

// Apply lru_op to each auxiliary component's device LRU that has data on this
// node.
template <typename LruOp>
void UnifiedTreeCore::for_each_component_lru(UnifiedTreeNode* node, LruOp&& lru_op,
                                             bool skip_existing) {
  for (const ComponentType ct : component_types_) {
    if (ct == BASE_COMPONENT_TYPE) {
      continue;  // Full uses leaf sets, not LRU
    }
    if (node->component(ct).value.has_value()) {
      UnifiedLRUList& lru = lru_list(ct);
      if (skip_existing && lru.in_list(node)) {
        continue;
      }
      lru_op(lru, node);
    }
  }
}

// ---- locks ----

namespace {

bool is_skipped(const std::vector<ComponentType>& skipped, ComponentType ct) noexcept {
  return std::find(skipped.begin(), skipped.end(), ct) != skipped.end();
}

}  // namespace

// inc_lock_ref: components in registry order (FULL's path lock, then
// MAMBA's single-node lock), except the skipped ones; the receipt records
// the anchor and what was skipped.
IncLockRefResult UnifiedTreeCore::inc_lock_ref(
    RadixNodeId node_id, const std::vector<ComponentType>& skip_lock_components) {
  UnifiedTreeNode* node = node_by_id(node_id);
  IncLockRefResult result;
  result.node_id = node->id;
  result.skipped_lock_components = skip_lock_components;
  for (TreeComponent* component : components_) {
    if (is_skipped(skip_lock_components, component->component_type())) {
      continue;
    }
    component->acquire_component_lock(*node, result);
  }
  update_evictable_leaf_sets(node);
  return result;
}

// Auxiliaries first (reversed order), each one the receipt acquired.
// skip_swa_and_below: SWA and the components whose eviction priority is below
// SWA's were released early; it needs an SWA component to name them.
void UnifiedTreeCore::release_components(UnifiedTreeNode* node, const DecLockRefParams& params,
                                         bool skip_swa_and_below, bool lock_host) {
  std::optional<int> swa_priority;
  if (skip_swa_and_below) {
    if (const TreeComponent* swa_component = component(ComponentType::SWA)) {
      swa_priority = swa_component->eviction_priority(false);
    }
  }
  for (auto it = components_.rbegin(); it != components_.rend(); ++it) {
    TreeComponent* const comp = *it;
    const ComponentType ct = comp->component_type();
    if (is_skipped(params.skipped_lock_components, ct)) {
      continue;
    }
    if (swa_priority.has_value() &&
        (ct == ComponentType::SWA || comp->eviction_priority(false) < *swa_priority)) {
      continue;
    }
    comp->release_component_lock(*node, params, lock_host);
  }
}

// dec_lock_ref.
DecLockRefResult UnifiedTreeCore::dec_lock_ref(RadixNodeId node_id, const DecLockRefParams& params,
                                               bool skip_swa) {
  UnifiedTreeNode* node = node_by_id(node_id);
  // The receipt must be released on the node it is anchored on.
  if (params.node_id.has_value() && *params.node_id != node->id) {
    throw std::logic_error("lock receipt anchored on node " + std::to_string(*params.node_id) +
                           " released on node " + std::to_string(node->id));
  }
  release_components(node, params, skip_swa);
  update_evictable_leaf_sets(node);
  // Delta from the components is not aggregated.
  return DecLockRefResult{};
}

IncLockRefResult UnifiedTreeCore::inc_host_lock_ref(RadixNodeId node_id) {
  auto* node = node_by_id(node_id);
  IncLockRefResult result;
  result.node_id = node_id;
  for (auto* comp : components_) comp->acquire_component_lock(*node, result, true);
  update_evictable_leaf_sets(node);
  return result;
}

DecLockRefResult UnifiedTreeCore::dec_host_lock_ref(RadixNodeId node_id,
                                                  const DecLockRefParams& params) {
  auto* node = node_by_id(node_id);
  if (!params.node_id || *params.node_id != node_id)
    throw std::logic_error("host lock receipt released on a different node");
  release_components(node, params, false, true);
  update_evictable_leaf_sets(node);
  return {};
}

// dec_swa_lock_only: the SWA window release, then the strictly
// lower-priority locks co-located on the node, skipping any the paired
// acquire never took.
DecSwaLockOnlyResult UnifiedTreeCore::dec_swa_lock_only(RadixNodeId node_id,
                                                        const DecLockRefParams& params) {
  DecSwaLockOnlyResult result;
  UnifiedTreeNode* node = node_by_id(node_id);
  if (params.node_id.has_value() && *params.node_id != node->id) {
    throw std::logic_error("lock receipt anchored on node " + std::to_string(*params.node_id) +
                           " released on node " + std::to_string(node->id));
  }
  TreeComponent* swa_component = component(ComponentType::SWA);
  if (swa_component == nullptr) {
    return result;
  }
  swa_component->release_window_lock(*node, params.swa_uuid_for_lock, result.device_frees);
  const int swa_priority = swa_component->eviction_priority(false);
  for (auto it = components_.rbegin(); it != components_.rend(); ++it) {
    TreeComponent* const comp = *it;
    if (is_skipped(params.skipped_lock_components, comp->component_type())) {
      continue;
    }
    if (comp->eviction_priority(false) < swa_priority) {
      comp->release_component_lock(*node, params);
    }
  }
  return result;
}

// CPU-tier plan collection. Component methods only read tree geometry.
bool UnifiedTreeCore::is_round_write_pending(const UnifiedTreeNode& node) const {
  if (!node.write_through_pending_id) return false;
  const auto* anchor = find_node(*node.write_through_pending_id);
  return anchor && anchor->write_back_queued;
}

std::pair<HostIndices, ComponentTransfers> UnifiedTreeCore::build_backup_spec(
    RadixNodeId node_id) const {
  const auto* node = node_by_id(node_id);
  const auto& value = node->component(BASE_COMPONENT_TYPE).value;
  if (!value) throw std::logic_error("HiCache backup requires device FULL KV");
  auto indices = std::make_shared<std::vector<std::int64_t>>();
  if (!node->backuped()) indices->assign(value->begin(), value->end());
  ComponentTransfers transfers;
  for (const auto* comp : components_) {
    const auto ct = comp->component_type();
    if (ct == BASE_COMPONENT_TYPE) continue;
    if (node->component(ct).host_value && !comp->needs_incremental_backup(*node)) continue;
    auto plan = comp->build_hicache_transfers(*node, CacheTransferPhase::BACKUP_HOST);
    if (!plan.empty()) transfers.emplace(ct, std::move(plan));
  }
  return {std::move(indices), std::move(transfers)};
}

std::optional<StorageBackupSpec> UnifiedTreeCore::build_storage_backup_spec(
    RadixNodeId node_id, bool pass_prefix_keys) const {
  const auto* node = node_by_id(node_id);
  if (!node->backuped()) return std::nullopt;
  StorageBackupSpec spec;
  if (pass_prefix_keys) spec.prefix_keys = UnifiedTreeNode::get_prefix_hash_values(node->parent);
  for (const auto* comp : components_) {
    const auto ct = comp->component_type();
    if (ct == BASE_COMPONENT_TYPE) continue;
    auto plan = comp->build_hicache_transfers(*node, CacheTransferPhase::BACKUP_STORAGE);
    if (!plan.empty()) spec.comp_xfers.emplace(ct, std::move(plan));
  }
  const auto& host = *node->component(BASE_COMPONENT_TYPE).host_value;
  spec.host_value = std::make_shared<const std::vector<std::int64_t>>(host.begin(), host.end());
  spec.token_ids = node->key;
  if (node->hash_value) spec.hash_value = *node->hash_value;
  return spec;
}

std::pair<PoolTransfer, ComponentTransfers> UnifiedTreeCore::build_load_back_spec(
    RadixNodeId node_id, std::optional<std::int32_t> mamba_pool_idx) const {
  const auto* node = node_by_id(node_id);
  auto kv = component(BASE_COMPONENT_TYPE)->build_hicache_transfers(
      *node, CacheTransferPhase::LOAD_BACK).at(0);
  ComponentTransfers transfers;
  for (const auto* comp : components_) {
    if (comp->component_type() == BASE_COMPONENT_TYPE) continue;
    auto plan = comp->build_hicache_transfers(*node, CacheTransferPhase::LOAD_BACK, mamba_pool_idx);
    if (!plan.empty()) transfers.emplace(comp->component_type(), std::move(plan));
  }
  const auto overlaps = [&](const PoolTransfer& transfer) {
    if (transfer.nodes_to_load) {
      for (const auto id : *transfer.nodes_to_load) {
        const auto pending = node_by_id(id)->load_back_pending_id;
        if (pending && *pending != node_id) return true;
      }
    }
    return false;
  };
  bool conflict = overlaps(kv);
  for (const auto& [_, plans] : transfers)
    for (const auto& plan : plans) conflict = overlaps(plan) || conflict;
  if (conflict) {
    PoolTransfer empty;
    empty.name = "kv";
    empty.host_indices = std::make_shared<const std::vector<std::int64_t>>();
    empty.nodes_to_load.emplace();
    return {std::move(empty), {}};
  }
  return {std::move(kv), std::move(transfers)};
}

// Component commits and acknowledgement bookkeeping.
void UnifiedTreeCore::commit_hicache_transfers(RadixNodeId node_id, CacheTransferPhase phase,
    const ComponentTransfers& transfers, std::vector<CacheAction>& actions,
    const PrefetchCommitArgs& prefetch) {
  auto* node = node_by_id(node_id);
  for (const auto& [ct, values] : transfers) {
    auto* comp = component(ct);
    if (!comp) throw std::logic_error("HiCache: transfer names an absent component");
    comp->commit_hicache_transfer(*node, phase, values, actions, prefetch);
  }
}

std::vector<PoolTransfer> UnifiedTreeCore::build_hicache_transfers(ComponentType ct,
    RadixNodeId node_id, CacheTransferPhase phase, const PrefetchTransferArgs& prefetch) const {
  const auto* comp = component(ct);
  if (!comp) throw std::logic_error("HiCache: transfer plan names an absent component");
  return comp->build_hicache_transfers(*node_by_id(node_id), phase, {}, prefetch);
}

void UnifiedTreeCore::commit_backup(RadixNodeId node_id, HostIndices host_indices,
    const ComponentTransfers& transfers) {
  auto* node = node_by_id(node_id);
  std::vector<CacheAction> actions;
  if (host_indices && !host_indices->empty()) {
    PoolTransfer kv;
    kv.name = "kv";
    kv.host_indices = std::move(host_indices);
    component(BASE_COMPONENT_TYPE)->commit_hicache_transfer(*node,
        CacheTransferPhase::BACKUP_HOST, std::span<const PoolTransfer>(&kv, 1), actions);
  }
  commit_hicache_transfers(node_id, CacheTransferPhase::BACKUP_HOST, transfers, actions);
  if (!actions.empty()) throw std::logic_error("HiCache: backup commit emitted actions");
}

std::vector<CacheAction> UnifiedTreeCore::commit_load_back(RadixNodeId node_id,
    HostIndices device_indices, PoolTransfer& kv, const ComponentTransfers& transfers) {
  auto* node = node_by_id(node_id);
  std::vector<CacheAction> actions;
  if (is_write_back && kv.nodes_to_load) {
    for (auto id : *kv.nodes_to_load) {
      auto* source = node_by_id(id);
      if (source->load_back_pending_id && *source->load_back_pending_id != node_id)
        throw std::logic_error("HiCache: FULL source is pinned by another load-back anchor");
      source->load_back_pending_id = node_id;
    }
  }
  kv.device_indices = std::move(device_indices);
  component(BASE_COMPONENT_TYPE)->commit_hicache_transfer(*node,
      CacheTransferPhase::LOAD_BACK, std::span<const PoolTransfer>(&kv, 1), actions);
  commit_hicache_transfers(node_id, CacheTransferPhase::LOAD_BACK, transfers, actions);
  update_evictable_leaf_sets(node);
  return actions;
}

bool UnifiedTreeCore::is_write_through_compatible() const {
  bool compatible = true;
  for_each_node([&](const UnifiedTreeNode& node) {
    if (!compatible || &node == root_node) return;
    if (!node.component(BASE_COMPONENT_TYPE).host_value) {
      for (const auto ct : component_types())
        if (ct != BASE_COMPONENT_TYPE && node.component(ct).host_value) compatible = false;
    } else if (node.parent != root_node && !node.parent->backuped()) {
      compatible = false;
    }
  });
  return compatible;
}

bool UnifiedTreeCore::is_full_host_value_settled(const UnifiedTreeNode& node) const {
  return !node.write_back_queued &&
      (!node.write_through_pending_id || is_round_write_pending(node));
}

bool UnifiedTreeCore::is_settled_full_host_duplicate(const UnifiedTreeNode& node) const {
  const auto& cd = node.component(BASE_COMPONENT_TYPE);
  return &node != root_node && cd.value && cd.host_value &&
      is_full_host_value_settled(node) && !node.load_back_pending_id;
}

void UnifiedTreeCore::update_duplicate_tracking(UnifiedTreeNode* node) {
  auto pos = duplicate_positions_.find(node->id);
  if (is_settled_full_host_duplicate(*node)) {
    if (pos == duplicate_positions_.end()) {
      full_host_duplicates_.push_back(node->id);
      duplicate_positions_.emplace(node->id, std::prev(full_host_duplicates_.end()));
    }
  } else if (pos != duplicate_positions_.end()) {
    full_host_duplicates_.erase(pos->second);
    duplicate_positions_.erase(pos);
  }
}

void UnifiedTreeCore::finish_load_back(RadixNodeId anchor_node_id) {
  for (auto* node = node_by_id(anchor_node_id); node && node != root_node; node = node->parent) {
    if (is_write_back) {
      if (node->load_back_pending_id != anchor_node_id) continue;
      node->load_back_pending_id.reset();
    }
    update_duplicate_tracking(node);
  }
}

std::vector<RadixNodeId> UnifiedTreeCore::mark_write_through_pending(
    std::span<const RadixNodeId> nodes, RadixNodeId ack_id) {
  std::vector<std::pair<std::size_t, RadixNodeId>> marked;
  for (auto id : nodes) {
    auto* node = node_by_id(id);
    if (!node->write_through_pending_id) node->write_through_pending_id = ack_id;
    else if (*node->write_through_pending_id != ack_id && !is_round_write_pending(*node))
      throw std::logic_error("HiCache: node already pending under a different write-through ack");
    std::size_t depth = 0;
    for (auto* parent = node->parent; parent; parent = parent->parent) ++depth;
    marked.emplace_back(depth, id);
  }
  std::sort(marked.begin(), marked.end());
  std::vector<RadixNodeId> result;
  for (const auto& [_, id] : marked) result.push_back(id);
  return result;
}

void UnifiedTreeCore::finish_write_through(std::span<const RadixNodeId> nodes, RadixNodeId ack_id) {
  const auto* ack = find_node(ack_id);
  const bool queued_copy = ack && ack->write_back_queued;
  for (auto id : nodes) {
    auto* node = node_by_id(id);
    if (node->write_through_pending_id == ack_id) {
      node->write_through_pending_id.reset();
      if (!queued_copy) update_duplicate_tracking(node);
    }
  }
}

// ---- match ----

// match_prefix (bigram view pruned).
UnifiedMatchResult UnifiedTreeCore::match_prefix(const MatchPrefixParams& params) {
  UnifiedMatchResult empty;
  empty.last_node = empty.last_host_node = empty.best_match_node = root_node->id;
  // Only whole pages are matched.
  const std::size_t key_len = params.key.size() / static_cast<std::size_t>(page_size) *
                              static_cast<std::size_t>(page_size);
  if (key_len == 0) {
    return empty;  // no LRU / time refresh
  }
  std::vector<const IndexTensor*> value;
  std::size_t best_match_device_value_len = 0;
  TreeMatchResult result = match_prefix_helper(params.key.first(key_len), params.extra_key,
                                               value, best_match_device_value_len);
  return match_post_processor(params, value, std::move(result), best_match_device_value_len);
}

// Separate host-aware and device anchors for HiCache.
TreeMatchResult UnifiedTreeCore::match_prefix_helper(std::span<const std::int64_t> key,
                                                     std::string_view extra_key,
                                                     std::vector<const IndexTensor*>& value,
                                                     std::size_t& best_value_len) {
  UnifiedTreeNode* node = root_node;
  std::size_t key_offset = 0;
  UnifiedTreeNode* best_match_node = node;
  UnifiedTreeNode* best_match_device_node = node;
  std::size_t best_match_device_value_len = 0;
  std::int64_t full_kv_hit_length = 0;
  // One validator per component, in component order (no heap allocation:
  // at most one per component type).
  std::array<MatchValidator, kNumComponentTypes> validators, device_validators;
  const std::size_t num_validators = components_.size();
  for (std::size_t i = 0; i < num_validators; ++i) {
    validators[i] = components_[i]->create_match_validator(!enable_hicache);
    if (enable_hicache) device_validators[i] = components_[i]->create_match_validator(true);
  }

  // Every validator runs (no short-circuit), since a validator may carry state
  // across the walk.
  const auto all_valid = [num_validators](auto& checks, const UnifiedTreeNode& candidate) {
    bool matched = true;
    for (std::size_t i = 0; i < num_validators; ++i) {
      const bool valid = checks[i](candidate);
      matched = matched && valid;
    }
    return matched;
  };
  const auto update_best_if_valid = [&](UnifiedTreeNode* candidate) {
    const bool matched = all_valid(validators, *candidate);
    if (matched) best_match_node = candidate;
    if (enable_hicache ? all_valid(device_validators, *candidate) : matched) {
      best_match_device_value_len = value.size();
      best_match_device_node = candidate;
    }
  };

  std::vector<CacheAction> match_actions;
  const bool has_extra = !extra_key.empty();
  while (key_offset < key.size()) {
    const auto it =
        node->children.find(query_child_key(extra_key, has_extra, key, key_offset));
    if (it == node->children.end()) {
      break;
    }
    UnifiedTreeNode* child = it->second;
    // Stop at an unbacked evicted FULL edge.
    if (child->evicted() && !child->backuped()) {
      break;
    }
    // Shared tokens, floored to a page.
    const std::size_t prefix_len = match_len(child->key, key, key_offset, key.size());
    full_kv_hit_length += static_cast<std::int64_t>(prefix_len);
    if (prefix_len < child->key.size()) {
      node = split_node(child, prefix_len, &match_actions);
      if (!node->evicted()) {
        value.push_back(&*node->component(BASE_COMPONENT_TYPE).value);
      }
      update_best_if_valid(node);
      break;
    }
    if (!child->evicted()) {
      value.push_back(&*child->component(BASE_COMPONENT_TYPE).value);
    }
    node = child;
    update_best_if_valid(node);
    key_offset += prefix_len;
  }

  TreeMatchResult result;
  result.cache_actions = std::move(match_actions);
  result.best_match_node = best_match_node;
  result.last_device_node = best_match_device_node;
  result.full_kv_hit_length = full_kv_hit_length;
  if (node != root_node) result.last_visited_node_id = node->id;
  best_value_len = best_match_device_value_len;
  return result;
}

// The auxiliary MATCH_END refresh, then last_access_time on best..root
// decreasing by 1e-5 per level toward the root, the components' tree-side
// finalizers, node ids out.
UnifiedMatchResult UnifiedTreeCore::match_post_processor(
    const MatchPrefixParams& params, const std::vector<const IndexTensor*>& value,
    TreeMatchResult result, std::size_t best_match_device_value_len) {
  UnifiedTreeNode* node_update = result.best_match_node;
  for (TreeComponent* component : components_) {
    if (component->component_type() == BASE_COMPONENT_TYPE) {
      continue;  // Full uses last_access_time, not LRU
    }
    component->refresh_lru(LRURefreshPhase::MATCH_END, *node_update, *root_node);
  }
  double cur_time = get_and_increase_time_counter();
  for (; node_update != nullptr; node_update = node_update->parent) {
    node_update->last_access_time = cur_time;
    cur_time -= 0.00001;
  }

  result.last_host_node = enable_hicache ? result.best_match_node : result.last_device_node;
  std::size_t total = 0;
  for (std::size_t i = 0; i < best_match_device_value_len; ++i) {
    total += value[i]->size();
  }
  const auto covered = device_prefix_covered_by_match(result.best_match_node);
  if (covered && covered->second > total) {
    result.last_device_node = covered->first;
    result.device_indices = collect_full_device_indices(covered->first->id, root_node->id);
  } else {
    result.device_indices.reserve(total);
    for (std::size_t i = 0; i < best_match_device_value_len; ++i) {
      result.device_indices.insert(result.device_indices.end(), value[i]->begin(),
                                   value[i]->end());
    }
  }
  result.host_hit_length = 0;

  for (TreeComponent* component : components_) {
    component->finalize_match_result_in_tree_core(result, params, value,
                                                  best_match_device_value_len);
  }
  // Expose only node ids outside the tree core.
  UnifiedMatchResult out;
  out.cache_actions = std::move(result.cache_actions);
  out.device_indices = std::move(result.device_indices);
  out.last_node = result.last_device_node->id;
  out.last_host_node = result.last_host_node->id;
  out.best_match_node = result.best_match_node->id;
  out.last_visited_node_id = result.last_visited_node_id;
  out.host_hit_length = result.host_hit_length;
  out.mamba_host_hit_length = result.mamba_host_hit_length;
  out.window_host_hit_lengths = result.window_host_hit_lengths;
  out.full_kv_hit_length = result.full_kv_hit_length;
  out.mamba_branching_seqlen = result.mamba_branching_seqlen;
  out.swa_branching_seqlen = result.swa_branching_seqlen;
  return out;
}

// A host-only checkpoint can cover GPU ancestors without their own recurrent
// state, but never crosses an evicted page.
std::optional<std::pair<UnifiedTreeNode*, std::size_t>>
UnifiedTreeCore::device_prefix_covered_by_match(UnifiedTreeNode* best_match_node) {
  if (!enable_hicache || best_match_node == root_node) return std::nullopt;
  const auto* mamba = static_cast<MambaComponent*>(component(ComponentType::MAMBA));
  if (!mamba || !mamba->mamba_host_only_checkpoint()) return std::nullopt;
  std::vector<UnifiedTreeNode*> path;
  for (auto* node = best_match_node; node != root_node; node = node->parent)
    path.push_back(node);
  std::array<MatchValidator, kNumComponentTypes> validators;
  std::size_t count = 0;
  for (auto* comp : components_) {
    if (comp->component_type() != ComponentType::MAMBA)
      validators[count++] = comp->create_match_validator(true);
  }
  auto* device_node = root_node;
  std::size_t device_len = 0, running_len = 0;
  for (auto it = path.rbegin(); it != path.rend(); ++it) {
    auto* node = *it;
    const auto& full = node->component(BASE_COMPONENT_TYPE).value;
    if (!full) break;
    running_len += full->size();
    bool accepted = true;
    for (std::size_t i = 0; i < count; ++i) accepted = validators[i](*node) && accepted;
    if (accepted) { device_node = node; device_len = running_len; }
  }
  return std::pair{device_node, device_len};
}

void UnifiedTreeCore::touch_node(UnifiedTreeNode* node) {
  node->last_access_time = get_and_increase_time_counter();
  if (node != root_node) {
    for (TreeComponent* component : components_) {
      if (component->component_type() == BASE_COMPONENT_TYPE) {
        continue;
      }
      component->refresh_lru(LRURefreshPhase::WALKDOWN, *node, *root_node);
    }
  }
}

// ---- insert ----

// begin_insert: start the insert, running to its first barrier or
// completion.
InsertStepResult UnifiedTreeCore::begin_insert(const InsertParams& params) {
  if (ongoing_insert_walk_state_.has_value()) {
    throw std::runtime_error("concurrent insert walks");
  }
  // The key is floored to whole pages; the value is cut to the key's length.
  const std::size_t key_len = params.key.size() / static_cast<std::size_t>(page_size) *
                              static_cast<std::size_t>(page_size);
  if (params.value.size() < key_len) {
    throw std::invalid_argument("UnifiedTreeCore::begin_insert: value shorter than key");
  }
  InsertParams aligned = params;
  aligned.key = params.key.first(key_len);
  aligned.value = params.value.first(key_len);

  touch_node(root_node);
  if (key_len == 0) {
    InsertStepResult step;
    step.result = UnifiedInsertResult{/*prefix_len=*/0, /*mamba_exist=*/true, root_node->id};
    return step;
  }

  InsertWalkState& state = ongoing_insert_walk_state_.emplace();
  state.phase = InsertPhase::WALK;
  state.node = root_node;
  state.params = aligned;
  state.result = UnifiedInsertResult{};
  if (params.track_adopted_ranges) state.result.adopted_ranges.emplace();
  return advance_insert();
}

std::vector<std::int32_t> UnifiedTreeCore::collect_full_device_indices(
    RadixNodeId from_node, RadixNodeId until_node) const {
  const auto* until = node_by_id(until_node);
  std::vector<const std::vector<std::int32_t>*> chunks;
  std::size_t total = 0;
  for (const auto* node = node_by_id(from_node); node != until; node = node->parent) {
    if (!node || !node->component(BASE_COMPONENT_TYPE).value)
      throw std::logic_error("collect_full_device_indices: path has no FULL device value");
    const auto& value = *node->component(BASE_COMPONENT_TYPE).value;
    chunks.push_back(&value);
    total += value.size();
  }
  std::vector<std::int32_t> result;
  result.reserve(total);
  for (auto it = chunks.rbegin(); it != chunks.rend(); ++it)
    result.insert(result.end(), (*it)->begin(), (*it)->end());
  return result;
}

// resume_insert.
InsertStepResult UnifiedTreeCore::resume_insert() {
  if (!ongoing_insert_walk_state_.has_value()) {
    throw std::runtime_error("no in-flight insert");
  }
  return advance_insert();
}

// end_insert: finish the insert (idempotent); returns the still-pending
// actions to drain.
std::vector<CacheAction> UnifiedTreeCore::end_insert() {
  std::vector<CacheAction> pending;
  if (ongoing_insert_walk_state_.has_value()) {
    pending = std::move(ongoing_insert_walk_state_->pending_actions);
  }
  ongoing_insert_walk_state_.reset();
  return pending;
}

// Run to the next barrier or to completion. A step that emits a
// non-deferrable action suspends the insert and flushes every pending action;
// deferrable ones batch until then.
InsertStepResult UnifiedTreeCore::advance_insert() {
  InsertWalkState& state = *ongoing_insert_walk_state_;
  while (true) {
    const std::size_t flushed_len = state.pending_actions.size();
    switch (state.phase) {
      case InsertPhase::WALK:
        insert_walk_step(state);
        break;
      case InsertPhase::COMMIT:
        insert_commit_step(state);
        break;
      case InsertPhase::TAIL: {
        insert_tail_step(state);
        InsertStepResult step;
        step.actions = std::move(state.pending_actions);
        step.result = state.result;
        ongoing_insert_walk_state_.reset();
        return step;
      }
    }
    bool barrier = false;
    for (std::size_t i = flushed_len; i < state.pending_actions.size(); ++i) {
      if (!is_deferrable_action(state.pending_actions[i])) {
        barrier = true;
        break;
      }
    }
    if (barrier) {
      InsertStepResult step;
      step.actions = std::move(state.pending_actions);
      state.pending_actions.clear();
      return step;
    }
  }
}

// Split receipts batch until the next barrier.
bool UnifiedTreeCore::is_deferrable_action(const CacheAction& action) noexcept {
  return std::holds_alternative<FreeDeviceKV>(action) ||
         std::holds_alternative<FreeDeviceKVFullOnly>(action) ||
         std::holds_alternative<UpdatePendingBackupOnNodeSplit>(action);
}

// Process one walked node.
void UnifiedTreeCore::insert_walk_step(InsertWalkState& state) {
  const InsertParams& params = state.params;
  const std::size_t offset = state.total_prefix_length;  // key = params.key[offset:]
  const std::size_t key_len = params.key.size();
  if (offset >= key_len) {
    state.phase = InsertPhase::COMMIT;  // child_key None
    return;
  }
  const auto it = state.node->children.find(
      query_child_key(params.extra_key, !params.extra_key.empty(), params.key, offset));
  if (it == state.node->children.end()) {
    state.phase = InsertPhase::COMMIT;
    return;
  }
  std::vector<CacheAction>& step_actions = state.pending_actions;
  UnifiedTreeNode* node = it->second;
  touch_node(node);
  const std::size_t prefix_len = match_len(node->key, params.key, offset, key_len);
  if (prefix_len < node->key.size()) {
    node = split_node(node, prefix_len, &step_actions);
  }

  if (node->evicted()) {
    unevict_node_on_insert(node, params.value.subspan(offset, prefix_len));
    state.result.record_adopted_range(BASE_COMPONENT_TYPE, offset, offset + prefix_len);
    for (TreeComponent* component : components_) {
      if (component->component_type() != BASE_COMPONENT_TYPE)
        component->recover_after_unevict(*node, prefix_len, offset, params,
                                          state.result, step_actions);
    }
    finish_insert_walk_node(state, node, prefix_len);
    return;
  }
  const std::span<const std::int32_t> value_slice = params.value.subspan(offset, prefix_len);
  auto consumed_from = static_cast<std::int64_t>(prefix_len);
  // Each component may claim ownership of the overlapping KV slots.
  for (TreeComponent* component : components_) {
    const std::int64_t comp_consumed_from = component->update_component_on_insert_overlap(
        *node, static_cast<std::int64_t>(prefix_len), static_cast<std::int64_t>(offset),
        value_slice, params, state.result, step_actions);
    consumed_from = std::min(consumed_from, comp_consumed_from);
  }

  const std::int64_t dup_start =
      std::max<std::int64_t>(0, params.prev_prefix_len - static_cast<std::int64_t>(offset));
  if (dup_start < consumed_from) {
    // The duplicate slice may straddle this request's own SWA eviction
    // floor; below it only the full side is still ours to release.
    const std::span<const std::int32_t> dup = value_slice.subspan(
        static_cast<std::size_t>(dup_start), static_cast<std::size_t>(consumed_from - dup_start));
    const std::int64_t abs_start = static_cast<std::int64_t>(offset) + dup_start;
    const auto swa_already_freed = static_cast<std::size_t>(
        std::min<std::int64_t>(std::max<std::int64_t>(params.get_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA) - abs_start, 0),
                               static_cast<std::int64_t>(dup.size())));
    if (swa_already_freed > 0) {
      const auto head = dup.first(swa_already_freed);
      step_actions.emplace_back(FreeDeviceKVFullOnly{{IndexTensor(head.begin(), head.end())}});
    }
    if (swa_already_freed < dup.size()) {
      const auto tail = dup.subspan(swa_already_freed);
      step_actions.emplace_back(FreeDeviceKV{{IndexTensor(tail.begin(), tail.end())}});
    }
  }

  finish_insert_walk_node(state, node, prefix_len);
}

void UnifiedTreeCore::finish_insert_walk_node(InsertWalkState& state,
                                              UnifiedTreeNode* node,
                                              std::size_t prefix_len) {
  if (static_cast<std::int64_t>(state.total_prefix_length + prefix_len) > state.params.inserted_len &&
      inc_hit_count_and_check(*node)) {
    state.pending_actions.emplace_back(insert_backup_action(state, *node));
  }
  state.node = node;
  state.total_prefix_length += prefix_len;
}

// Create the tail leaf and run the commit hooks.
void UnifiedTreeCore::insert_commit_step(InsertWalkState& state) {
  const InsertParams& params = state.params;
  const std::size_t offset = state.total_prefix_length;
  if (offset < params.key.size()) {
    state.result.record_adopted_range(BASE_COMPONENT_TYPE, offset, params.key.size());
    state.target_node =
        add_new_node(state.node, params.key.subspan(offset), params.value.subspan(offset),
                     !params.extra_key.empty(), params.extra_key);
    state.is_new_leaf = true;
  } else {
    state.target_node = state.node;
  }

  state.result.prefix_len = static_cast<std::int64_t>(offset);
  state.result.last_node = state.target_node->id;
  for (TreeComponent* component : components_) {
    component->commit_insert_component_data(*state.target_node, state.is_new_leaf, params,
                                            state.result, state.pending_actions);
  }
  state.phase = InsertPhase::TAIL;
}

bool UnifiedTreeCore::inc_hit_count_and_check(UnifiedTreeNode& node) {
  if (node.evicted() || is_write_back) return false;
  ++node.hit_count;
  return enable_hicache && !node.backuped() && node.hit_count >= write_through_threshold;
}

bool UnifiedTreeCore::should_backup_after_insert(InsertWalkState& state) {
  if (is_write_back) return false;
  auto& node = *state.target_node;
  if (state.is_new_leaf) {
    return static_cast<std::int64_t>(state.total_prefix_length + node.key.size()) >
               state.params.inserted_len && inc_hit_count_and_check(node);
  }
  if (!enable_hicache || !node.backuped() || node.write_through_pending_id) return false;
  for (const auto* comp : components_) {
    if (comp->component_type() != BASE_COMPONENT_TYPE && comp->needs_incremental_backup(node))
      return true;
  }
  return false;
}

BackupKV UnifiedTreeCore::build_backup_kv_action(RadixNodeId node_id, bool write_back,
                                                std::optional<RadixNodeId> stop_at) const {
  const auto* node = node_by_id(node_id);
  BackupKV result{{node_id}};
  if (!write_back) {
    for (auto* ancestor = node->parent; ancestor && ancestor != root_node &&
         ancestor->id != stop_at && !ancestor->backuped(); ancestor = ancestor->parent) {
      result.node_ids.push_back(ancestor->id);
    }
    std::reverse(result.node_ids.begin(), result.node_ids.end());
  }
  return result;
}

BackupKV UnifiedTreeCore::insert_backup_action(InsertWalkState& state, UnifiedTreeNode& node) {
  if (!is_host_memory_buffer_only) return build_backup_kv_action(node.id);
  const auto stop = state.backup_chain_tail;
  state.backup_chain_tail = node.id;
  return build_backup_kv_action(node.id, false, stop);
}

// Refreshed components precede the backup action.
void UnifiedTreeCore::insert_tail_step(InsertWalkState& state) {
  if (state.target_node != root_node) {
    for (TreeComponent* component : components_) {
      if (component->component_type() == BASE_COMPONENT_TYPE) {
        continue;
      }
      component->refresh_lru(LRURefreshPhase::INSERT_END, *state.target_node, *root_node);
    }
  }
  if (should_backup_after_insert(state)) {
    state.pending_actions.emplace_back(insert_backup_action(state, *state.target_node));
  }
}

// `child` keeps its id and the deeper part of the key; the new prefix node
// takes the first split_len tokens.
UnifiedTreeNode* UnifiedTreeCore::split_node(UnifiedTreeNode* child, std::size_t split_len,
                                            std::vector<CacheAction>* actions) {
  if (split_len == 0 || split_len % static_cast<std::size_t>(page_size) != 0) {
    throw std::logic_error("UnifiedTreeCore: split off a page boundary");
  }
  // The child key of the pre-split key.
  const ChildKey parent_slot = child_key(child);
  UnifiedTreeNode* node = new_node();
  node->schedule_edge_order = child->schedule_edge_order;
  node->children.emplace(child_key(child, split_len), child);
  node->parent = child->parent;
  node->has_extra = child->has_extra;
  node->extra = child->extra;
  node->key.assign(child->key.begin(), child->key.begin() + static_cast<std::ptrdiff_t>(split_len));
  node->creation_time = child->creation_time;
  node->hit_count = child->hit_count;

  node->load_back_pending_id = child->load_back_pending_id;
  node->write_through_pending_id = child->write_through_pending_id;
  child->parent = node;
  child->key.erase(child->key.begin(), child->key.begin() + static_cast<std::ptrdiff_t>(split_len));
  std::tie(node->hash_value, child->hash_value) = mem_cache::split_node_hash_value(
      child->hash_value, split_len, static_cast<std::size_t>(page_size));

  for (TreeComponent* component : components_) {
    component->redistribute_on_node_split(*node, *child);
  }
  node->parent->children[parent_slot] = node;
  if (actions && (child->write_through_pending_id || is_host_memory_buffer_only)) {
    actions->emplace_back(UpdatePendingBackupOnNodeSplit{
        child->write_through_pending_id, child->id, node->id, child->id});
  }

  for_each_component_lru(
      node, [child](UnifiedLRUList& lru, UnifiedTreeNode* n) { lru.insert_after(child, n); },
      /*skip_existing=*/true);
  child->last_access_time = get_and_increase_time_counter();

  update_evictable_leaf_sets(node);
  update_evictable_leaf_sets(child);
  update_duplicate_tracking(node);
  return node;
}

UnifiedTreeNode* UnifiedTreeCore::add_new_node(UnifiedTreeNode* parent,
                                               std::span<const std::int64_t> key,
                                               std::span<const std::int32_t> value,
                                               bool has_extra, std::string_view extra) {
  UnifiedTreeNode* node = new_node();
  node->parent = parent;
  node->has_extra = has_extra;
  node->extra = std::string(extra);
  node->key.assign(key.begin(), key.end());
  node->component(BASE_COMPONENT_TYPE).value.emplace(value.begin(), value.end());
  if (node->key.empty() || node->key.size() % static_cast<std::size_t>(page_size) != 0 ||
      value.size() != node->key.size()) {
    throw std::logic_error("UnifiedTreeCore: node key is not whole pages");
  }
  node->schedule_edge_order = node->id;
  parent->children[child_key(node)] = node;
  component_evictable_size_[index_of(BASE_COMPONENT_TYPE)] +=
      static_cast<std::int64_t>(value.size());
  if (enable_storage) node->hash_value = compute_node_hash_values(*node, page_size);
  update_evictable_leaf_sets(node);
  update_evictable_leaf_sets(parent);
  return node;
}

// insert_host. Under write-through the walk refills host tombstones on
// the matched path and counts the already-backed prefix; under write-back
// the whole match counts (device copies stay authoritative).
UnifiedInsertResult UnifiedTreeCore::insert_host(RadixNodeId node_id,
                                                 std::span<const std::int64_t> key,
                                                 bool has_extra, std::string_view extra,
                                                 std::span<const std::int64_t> host_value,
                                                 std::span<const std::string> hash_value) {
  UnifiedTreeNode* node = node_by_id(node_id);
  const std::size_t total_len = key.size();
  const auto page = static_cast<std::size_t>(page_size);
  touch_node(node);
  UnifiedInsertResult result;
  if (total_len == 0) {
    result.mamba_exist = true;
    return result;
  }
  if (total_len % page != 0 || host_value.size() != total_len ||
      hash_value.size() != total_len / page)
    throw std::logic_error("insert_host: key, host value and page hashes disagree");

  std::size_t offset = 0, matched_length = 0, host_prefix_len = 0;
  UnifiedTreeNode* refilled_host_node = nullptr;
  std::vector<CacheAction> cache_actions;
  auto child = node->children.find(query_child_key(extra, has_extra, key, 0));
  while (offset < total_len && child != node->children.end()) {
    node = child->second;
    touch_node(node);
    const std::size_t prefix_len = match_len(node->key, key, offset, total_len);
    const auto matched_host_value = host_value.subspan(offset, prefix_len);
    const auto matched_hash_value = hash_value.subspan(offset / page, prefix_len / page);
    offset += prefix_len;
    matched_length += prefix_len;
    if (prefix_len < node->key.size()) node = split_node(node, prefix_len, &cache_actions);
    if (!is_write_back) {
      auto& full = node->component(BASE_COMPONENT_TYPE);
      if (!full.host_value) {
        full.host_value.emplace(matched_host_value.begin(), matched_host_value.end());
        if (!node->hash_value)
          node->hash_value.emplace(matched_hash_value.begin(), matched_hash_value.end());
        update_evictable_leaf_sets(node);
        if (node->parent) update_evictable_leaf_sets(node->parent);
        update_duplicate_tracking(node);
        refilled_host_node = node;
      } else {
        if (refilled_host_node)
          throw std::logic_error(
              "write-through host-prefix invariant broken: encountered backed node " +
              std::to_string(node->id) + " below a refilled host tombstone");
        host_prefix_len += prefix_len;
      }
    }
    if (offset < total_len)
      child = node->children.find(query_child_key(extra, has_extra, key, offset));
  }

  result.prefix_len = static_cast<std::int64_t>(is_write_back ? matched_length : host_prefix_len);
  result.total_len = static_cast<std::int64_t>(total_len);
  result.cache_actions = std::move(cache_actions);
  if (offset == total_len) {
    if (node != root_node &&
        (refilled_host_node || node->component(BASE_COMPONENT_TYPE).host_value))
      result.inserted_host_node = node->id;
    return result;
  }
  // Drop the refill only under write-through (a non-write-back policy).
  if (node != root_node && !node->backuped() && !is_write_back) {
    std::cerr << "HiCache prefetch dropped " << (total_len - offset)
              << "-token refill under un-backed-up node " << node->id << '\n';
    result.host_insert_dropped = true;
    return result;
  }
  UnifiedTreeNode* added = new_node();
  added->parent = node;
  added->has_extra = has_extra;
  added->extra = std::string(extra);
  added->key.assign(key.begin() + static_cast<std::ptrdiff_t>(offset), key.end());
  added->schedule_edge_order = added->id;
  added->hash_value.emplace(hash_value.begin() + static_cast<std::ptrdiff_t>(offset / page),
                            hash_value.end());
  added->component(BASE_COMPONENT_TYPE)
      .host_value.emplace(host_value.begin() + static_cast<std::ptrdiff_t>(offset), host_value.end());
  node->children[child_key(added)] = added;
  update_evictable_leaf_sets(added);
  update_evictable_leaf_sets(node);
  result.inserted_host_node = added->id;
  return result;
}

std::optional<std::string> UnifiedTreeCore::prefetch_anchor_extra_key(RadixNodeId node_id) const {
  const UnifiedTreeNode* node = node_by_id(node_id);
  if (node == root_node || !node->has_extra) return std::nullopt;
  return node->extra;
}

// Fresh request slots become tree-owned immediately.
void UnifiedTreeCore::unevict_node_on_insert(UnifiedTreeNode* node,
                                             std::span<const std::int32_t> fresh_value) {
  auto& cd = node->component(BASE_COMPONENT_TYPE);
  if (cd.value) throw std::logic_error("unevict_node_on_insert: FULL is already resident");
  cd.value.emplace(fresh_value.begin(), fresh_value.end());
  auto& sizes = cd.lock_ref > 0 ? component_protected_size_ : component_evictable_size_;
  sizes[index_of(BASE_COMPONENT_TYPE)] += static_cast<std::int64_t>(fresh_value.size());
  update_evictable_leaf_sets(node);
  update_duplicate_tracking(node);
  if (node->parent) update_evictable_leaf_sets(node->parent);
}

// Updates both tiers' evictable leaf sets.
void UnifiedTreeCore::update_evictable_leaf_sets(UnifiedTreeNode* node) {
  if (is_device_leaf(node)) {
    evictable_device_leaves.insert(node->id);
  } else {
    evictable_device_leaves.erase(node->id);
  }
  if (is_host_leaf(node)) evictable_host_leaves.insert(node->id);
  else evictable_host_leaves.erase(node->id);
}

bool UnifiedTreeCore::is_host_leaf(const UnifiedTreeNode* node) const {
  if (node == root_node || !node->evicted() || !node->backuped() ||
      !node->children.empty()) return false;
  for (auto ct : component_types_) {
    const auto& cd = node->component(ct);
    if (cd.lock_ref > 0 || cd.host_lock_ref > 0) return false;
  }
  return true;
}

// ---- eviction ----

void UnifiedTreeCore::evict_device_start(ComponentType component_type, std::int64_t request_cnt) {
  TreeComponent* component = this->component(component_type);
  if (component == nullptr) {
    throw std::out_of_range(std::string("UnifiedTreeCore: no ") + to_string(component_type) +
                            " component");
  }
  component->evict_device_start(request_cnt);
}

// evict_device_next_node: the walk reads running totals; the result
// carries only this step's delta.
EvictDeviceNextNodeResult UnifiedTreeCore::evict_device_next_node(ComponentType component_type,
                                                                  const Tracker& tracker) {
  EvictDeviceNextNodeResult result;
  Tracker updated_tracker = tracker;
  if (pending_internal_evictions_.contains(component_type))
    throw std::logic_error("finish pending internal eviction before advancing");
  auto step = component(component_type)->evict_device_next_node(
      updated_tracker, result.device_frees, result.host_frees);
  if (auto* backup = std::get_if<InternalStateBackup>(&step)) {
    pending_internal_evictions_[component_type] = backup->node_id;
    if (component_type == ComponentType::MAMBA) result.mamba_backup_node_id = backup->node_id;
    else { result.swa_backup_node_id = backup->node_id; result.swa_backup_num_tokens = backup->num_tokens; }
  } else if (auto* node = std::get_if<RadixNodeId>(&step)) result.node_id = *node;
  bool any_delta = false;
  for (std::size_t i = 0; i < kNumComponentTypes; ++i) {
    const std::int64_t delta = updated_tracker[i] - tracker[i];
    if (delta != 0) {
      result.tracker[i] = delta;
      any_delta = true;
    }
  }
  result.made_progress = result.node_id.has_value() || any_delta ||
      result.mamba_backup_node_id || result.swa_backup_node_id ||
      !result.device_frees.empty() || !result.host_frees.empty();
  return result;
}

void UnifiedTreeCore::evict_device_end(ComponentType component_type) {
  if (write_back_queued_count_ != 0) throw std::logic_error("device walk ended with queued write-back victims");
  component(component_type)->evict_device_end();
  pending_internal_evictions_.erase(component_type);
  retired_nodes_.clear();  // no walk state points at them any more
}

// Leaf eviction: defer an unbacked write-back leaf until its copy settles.
EvictDeviceLeafResult UnifiedTreeCore::evict_device_leaf(RadixNodeId node_id, bool write_back) {
  EvictDeviceLeafResult result;
  UnifiedTreeNode* node = node_by_id(node_id);
  if (!is_device_leaf(node) && !is_device_walk_candidate(node)) {
    throw std::logic_error("UnifiedTreeCore: node " + std::to_string(node->id) +
                           " is not a D-leaf");
  }
  if (node->write_through_pending_id && !(is_round_write_pending(*node) && !node->backuped()))
    throw std::logic_error("device leaf still has a pending write");
  if (!node->backuped() && write_back) {
    result.backup_kv = build_backup_kv_action(node_id, true);
    return result;
  }
  if (node->backuped()) {
    auto demoted = demote(node_id);
    result.device_frees = std::move(demoted.device_frees);
    result.host_frees = std::move(demoted.host_frees);
    result.tracker = demoted.tracker;
  } else {
    delete_unbacked_device_leaf(node, result.tracker, result.device_frees, result.host_frees);
  }
  return result;
}

// Deferred internal tombstone: no mutation before its backup attempt.
EvictDeviceNextNodeResult UnifiedTreeCore::finish_internal_component_eviction(
    ComponentType ct, RadixNodeId id) {
  auto* comp = component(ct);
  if (!comp->is_evict_device_ongoing() || !pending_internal_evictions_.contains(ct) ||
      pending_internal_evictions_.at(ct) != id)
    throw std::logic_error("no matching pending internal eviction");
  pending_internal_evictions_.erase(ct);
  EvictDeviceNextNodeResult result;
  result.made_progress = true;
  auto* node = find_node(id);
  auto& lru = lru_list(ct);
  if (!node || !node->component(ct).value || node->component(ct).lock_ref > 0 ||
      (ct == ComponentType::MAMBA && node->load_back_pending_id) || !lru.in_list(node)) return result;
  if (evictable_device_leaves.contains(id) ||
      (ct == ComponentType::MAMBA && !node->component(BASE_COMPONENT_TYPE).value)) {
    comp->set_device_eviction_cursor(node);
    return result;
  }
  evict_component_and_detach_lru(node, *comp, result.device_frees, result.host_frees,
                                EvictLayer::DEVICE, &result.tracker);
  cascade_evict(node, *comp, result.tracker, result.device_frees, result.host_frees);
  return result;
}

std::int64_t UnifiedTreeCore::mark_write_back_queued(RadixNodeId id,
    std::span<const RadixNodeId> copied) {
  auto* node = node_by_id(id);
  if (node->write_back_queued || node->evicted())
    throw std::logic_error("write-back victim is already queued or has no device value");
  // Resolve the complete list before mutating.
  std::vector<UnifiedTreeNode*> covered;
  for (auto other : copied) covered.push_back(node_by_id(other));
  node->write_back_queued = true;
  ++write_back_queued_count_;
  if (!covered.empty()) {
    for (auto* other : covered) if (other != node) update_duplicate_tracking(other);
    if (!duplicate_positions_.contains(id)) {
      full_host_duplicates_.push_back(id);
      duplicate_positions_.emplace(id, std::prev(full_host_duplicates_.end()));
    }
  }
  return component(BASE_COMPONENT_TYPE)->value_len(*node);
}

DropSubtreeNoHostResult UnifiedTreeCore::drop_subtree_no_host(RadixNodeId id) {
  DropSubtreeNoHostResult result;
  auto* node = node_by_id(id);
  if (!is_device_leaf(node) || node->backuped() || node->write_through_pending_id)
    throw std::logic_error("host-pressure drop requires an unbacked device leaf");
  auto locked = [](const UnifiedTreeNode& n) {
    return n.write_through_pending_id || n.load_back_pending_id ||
        std::any_of(n.component_data.begin(), n.component_data.end(),
            [](const auto& cd) { return cd.lock_ref > 0 || cd.host_lock_ref > 0; });
  };
  if (locked(*node)) return result;
  std::vector<UnifiedTreeNode*> descendants, stack;
  const auto push_children = [&](const UnifiedTreeNode* parent) {
    std::vector<UnifiedTreeNode*> children;
    for (const auto& [_, child] : parent->children) children.push_back(child);
    std::sort(children.begin(), children.end(), [](auto* a, auto* b) {
      return a->schedule_edge_order < b->schedule_edge_order;
    });
    stack.insert(stack.end(), children.begin(), children.end());
  };
  push_children(node);
  while (!stack.empty()) {
    auto* cur = stack.back(); stack.pop_back();
    if (locked(*cur)) return result;
    descendants.push_back(cur);
    push_children(cur);
  }
  for (auto it = descendants.rbegin(); it != descendants.rend(); ++it) {
    auto* desc = *it;
    if (!desc->evicted() || !desc->backuped()) throw std::logic_error("drop descendant is not host-only");
    release_all_component_layers(desc, result.tracker, result.device_frees, result.host_frees);
    remove_leaf_from_parent(desc);
  }
  delete_unbacked_device_leaf(node, result.tracker, result.device_frees, result.host_frees);
  result.is_dropped = true;
  return result;
}

// Demote: acknowledgements must settle the backup before device slots retire.
DemoteResult UnifiedTreeCore::demote(RadixNodeId node_id) {
  auto* node = node_by_id(node_id);
  if (node->evicted() || !node->backuped() || node->write_through_pending_id)
    throw std::logic_error("UnifiedTreeCore: demotion requires a settled host backup and device value");
  if (node->write_back_queued) {
    node->write_back_queued = false;
    --write_back_queued_count_;
  }
  DemoteResult result;
  auto& trigger = *component(BASE_COMPONENT_TYPE);
  evict_component_and_detach_lru(node, trigger, result.device_frees, result.host_frees,
                                EvictLayer::DEVICE, &result.tracker);
  cascade_evict(node, trigger, result.tracker, result.device_frees, result.host_frees);
  for (const auto ct : component_types_)
    if (ct != BASE_COMPONENT_TYPE && node->component(ct).host_value && !host_lru_list(ct).in_list(node))
      host_lru_list(ct).insert_mru(node);
  update_evictable_leaf_sets(node->parent);
  return result;
}

bool UnifiedTreeCore::is_device_walk_candidate(const UnifiedTreeNode* node) const {
  if (evictable_device_leaves.contains(node->id)) return !node->write_back_queued;
  if (!is_write_back || node == root_node || node->evicted() || node->write_back_queued ||
      any_component_locked(*node) ||
      (node->write_through_pending_id && !is_round_write_pending(*node))) return false;
  for (const auto& [_, child] : node->children)
    if (child->component(BASE_COMPONENT_TYPE).value && !child->write_back_queued) return false;
  return true;
}

bool UnifiedTreeCore::can_reclaim_full_host_duplicate(const UnifiedTreeNode* node) const {
  const auto& cd = node->component(BASE_COMPONENT_TYPE);
  return node != root_node && cd.value && cd.host_value && is_full_host_value_settled(*node) &&
         !node->load_back_pending_id && cd.host_lock_ref == 0;
}

void UnifiedTreeCore::reclaim_full_host_duplicates(std::int64_t count, Tracker& tracker,
    ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  std::vector<RadixNodeId> swept;
  for (const bool spare_demotes : {true, false}) {
    if (tracker[index_of(BASE_COMPONENT_TYPE)] >= count) break;
    for (const auto id : full_host_duplicates_) {
      if (tracker[index_of(BASE_COMPONENT_TYPE)] >= count) break;
      auto* node = node_by_id(id);
      const auto& cd = node->component(BASE_COMPONENT_TYPE);
      if (!cd.value || !cd.host_value || node->write_back_queued) {
        swept.push_back(id);
        continue;
      }
      if ((spare_demotes && is_device_walk_candidate(node)) ||
          !can_reclaim_full_host_duplicate(node)) continue;
      evict_component_and_detach_lru(node, *component(BASE_COMPONENT_TYPE), device_frees,
                                    host_frees, EvictLayer::HOST, &tracker);
      write_back_duplicate_reclaim_digest =
          (write_back_duplicate_reclaim_digest * 1000003 + id + 1) & ((1ULL << 42) - 1);
      swept.push_back(id);
    }
  }
  for (const auto id : swept) {
    const auto it = duplicate_positions_.find(id);
    if (it != duplicate_positions_.end()) {
      full_host_duplicates_.erase(it->second);
      duplicate_positions_.erase(it);
    }
  }
}

DriveHostEvictionResult UnifiedTreeCore::drive_host_eviction(ComponentType ct, std::int64_t count) {
  DriveHostEvictionResult result;
  if (auto* comp = component(ct)) {
    if (is_write_back && ct == BASE_COMPONENT_TYPE)
      reclaim_full_host_duplicates(count, result.tracker, result.device_frees, result.host_frees);
    comp->drive_host_eviction(count, result.tracker, result.device_frees, result.host_frees);
  }
  return result;
}

void UnifiedTreeCore::evict_host_leaf(UnifiedTreeNode* node, Tracker& tracker,
    ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  if (!is_host_leaf(node)) throw std::logic_error("UnifiedTreeCore: node is not an H-leaf");
  for (auto* comp : components_) {
    const auto [_, host_freed] = evict_component_and_detach_lru(
        node, *comp, device_frees, host_frees, EvictLayer::ALL, nullptr);
    tracker[index_of(comp->component_type())] += host_freed;
  }
  evictable_host_leaves.erase(node->id);
  auto* parent = node->parent;
  remove_leaf_from_parent(node);
  iteratively_delete_tombstone_ancestors(parent, tracker, device_frees, host_frees);
}

// FULL then MAMBA evict_component with target ALL, detached from the LRUs and
// the leaf set.
void UnifiedTreeCore::release_all_component_layers(UnifiedTreeNode* node, Tracker& tracker,
                                                   ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  for (TreeComponent* component : components_) {
    evict_component_and_detach_lru(node, *component, device_frees, host_frees, EvictLayer::ALL, &tracker);
  }
  evictable_device_leaves.erase(node->id);
  evictable_host_leaves.erase(node->id);
}

// The tombstone cleanup walks the ancestors from the deleted node's parent,
// taken before the node is destroyed.
void UnifiedTreeCore::delete_unbacked_device_leaf(UnifiedTreeNode* node, Tracker& tracker,
                                                  ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  release_all_component_layers(node, tracker, device_frees, host_frees);
  UnifiedTreeNode* parent = node->parent;
  remove_leaf_from_parent(node);  // retired: off the tree, still allocated
  update_evictable_leaf_sets(parent);
  iteratively_delete_tombstone_ancestors(parent, tracker, device_frees, host_frees);
}

// Evict the lower-or-equal priority components on the node along with the
// trigger.
void UnifiedTreeCore::cascade_evict(UnifiedTreeNode* node, TreeComponent& trigger,
                                    Tracker& tracker, ComponentFrees& device_frees, HostComponentFrees& host_frees,
                                    EvictLayer target) {
  const bool is_leaf = is_cascade_evict_leaf(node, target);
  bool base_evicted = false;
  for (TreeComponent* component : components_) {
    if (should_cascade_evict_component(node, trigger, *component, target, is_leaf)) {
      evict_component_and_detach_lru(node, *component, device_frees, host_frees, target, &tracker);
      if (component->component_type() == BASE_COMPONENT_TYPE) {
        base_evicted = true;
      }
    }
  }
  // The FULL value is tombstoned only now: components freed above may still
  // read it (FullComponent.evict_component defers it).
  if (target == EvictLayer::DEVICE && trigger.component_type() == BASE_COMPONENT_TYPE) {
    node->component(trigger.component_type()).value.reset();
  }
  if (has_layer(target, EvictLayer::DEVICE) && base_evicted) {
    node->component(BASE_COMPONENT_TYPE).value.reset();
  }
  update_evictable_leaf_sets(node);
}

// Each tier has its own leaf set.
bool UnifiedTreeCore::is_cascade_evict_leaf(const UnifiedTreeNode* node,
                                            EvictLayer target) const {
  if (target == EvictLayer::DEVICE) {
    return evictable_device_leaves.count(node->id) != 0;
  }
  return target == EvictLayer::HOST && evictable_host_leaves.contains(node->id);
}

// Session refs are not implemented.
bool UnifiedTreeCore::should_cascade_evict_component(const UnifiedTreeNode* node,
                                                     const TreeComponent& trigger,
                                                     const TreeComponent& comp,
                                                     EvictLayer target, bool is_leaf) {
  const int trigger_priority = trigger.eviction_priority(is_leaf);
  if (comp.eviction_priority(is_leaf) > trigger_priority) {
    return false;
  }
  if (&comp == &trigger || !comp.node_has_component_data(*node, target)) {
    return false;
  }
  const ComponentData& cd = node->component(comp.component_type());
  // A comp whose true internal priority outranks the trigger is only a
  // candidate because leaf-collapse flattened priorities; a lock on it is a
  // legitimate pin. A lock on a strictly-lower tier is a real strand.
  if (comp.eviction_priority(false) >= trigger.eviction_priority(false)) {
    if (has_layer(target, EvictLayer::HOST) && cd.host_lock_ref != 0) return false;
    if (has_layer(target, EvictLayer::DEVICE) && cd.lock_ref != 0) {
      return false;
    }
  }
  if (has_layer(target, EvictLayer::DEVICE) && cd.lock_ref != 0) {
    throw std::logic_error("UnifiedTreeCore: cascade eviction of a locked component");
  }
  if (has_layer(target, EvictLayer::HOST) && cd.host_lock_ref != 0)
    throw std::logic_error("UnifiedTreeCore: cascade eviction of a host-locked component");
  return true;
}

// Queued victims cannot be deleted.
void UnifiedTreeCore::remove_leaf_from_parent(UnifiedTreeNode* node) {
  if (node->write_back_queued)
    throw std::logic_error("UnifiedTreeCore: deleting a queued write-back node");
  const auto duplicate = duplicate_positions_.find(node->id);
  if (duplicate != duplicate_positions_.end()) {
    full_host_duplicates_.erase(duplicate->second);
    duplicate_positions_.erase(duplicate);
  }
  const auto it = node->parent->children.find(child_key(node));
  if (it == node->parent->children.end() || it->second != node) {
    throw std::logic_error("UnifiedTreeCore: node is not its parent's child");
  }
  node->parent->children.erase(it);
  unregister_node(node);
}

// Unbacked-token tracking is not implemented.
std::pair<std::int64_t, std::int64_t> UnifiedTreeCore::evict_component_and_detach_lru(
    UnifiedTreeNode* node, TreeComponent& comp, ComponentFrees& device_frees, HostComponentFrees& host_frees,
    EvictLayer target, Tracker* tracker) {
  const auto [device_freed, host_freed] = comp.evict_component(*node, device_frees, host_frees, target);
  const ComponentType ct = comp.component_type();
  if (tracker != nullptr) {
    if (has_layer(target, EvictLayer::DEVICE)) {
      (*tracker)[index_of(ct)] += device_freed;
    } else if (has_layer(target, EvictLayer::HOST)) {
      (*tracker)[index_of(ct)] += host_freed;
    }
  }
  if (has_layer(target, EvictLayer::DEVICE)) {
    UnifiedLRUList& lru = lru_list(ct);
    if (lru.in_list(node)) {
      lru.remove_node(node);
    }
  }
  if (has_layer(target, EvictLayer::HOST)) {
    auto& lru = host_lru_list(ct);
    if (lru.in_list(node)) lru.remove_node(node);
  }
  return {device_freed, host_freed};
}

// Preserve either live FULL tier and all lock receipts; delete only childless,
// unlocked tombstones.
void UnifiedTreeCore::iteratively_delete_tombstone_ancestors(UnifiedTreeNode* cur,
                                                             Tracker& tracker,
                                                             ComponentFrees& device_frees, HostComponentFrees& host_frees) {
  while (cur != root_node && cur->children.empty()) {
    bool host_locked = false;
    for (const auto ct : component_types_) host_locked |= cur->component(ct).host_lock_ref > 0;
    if (any_component_locked(*cur) || host_locked) {
      break;
    }
    if (cur->component(BASE_COMPONENT_TYPE).value.has_value()) {
      update_evictable_leaf_sets(cur);
      break;
    }
    // Full device absent: clean up orphaned auxiliary device data.
    for (TreeComponent* component : components_) {
      if (component->node_has_component_data(*cur)) {
        evict_component_and_detach_lru(cur, *component, device_frees, host_frees, EvictLayer::DEVICE,
                                       &tracker);
      }
    }
    if (cur->backuped()) {
      update_evictable_leaf_sets(cur);
      break;
    }
    for (auto* comp : components_)
      if (comp->node_has_component_data(*cur, EvictLayer::HOST))
        evict_component_and_detach_lru(cur, *comp, device_frees, host_frees,
                                      EvictLayer::HOST, &tracker);
    evictable_host_leaves.erase(cur->id);
    UnifiedTreeNode* parent = cur->parent;
    remove_leaf_from_parent(cur);
    update_evictable_leaf_sets(parent);
    cur = parent;
  }
}

// FULL device value present, no child with a FULL device value, no component
// locked, not root.
bool UnifiedTreeCore::is_device_leaf(const UnifiedTreeNode* node) const {
  if (node == root_node || node->evicted()) {
    return false;
  }
  // Any locked component counts: components that are not registered never
  // hold a lock.
  if (any_component_locked(*node)) {
    return false;
  }
  for (const auto& [_, child] : node->children) {
    if (child->component(BASE_COMPONENT_TYPE).value.has_value()) {
      return false;
    }
  }
  return true;
}

// set_component_device_value: store an auxiliary component's device
// value (no host LRU to leave).
void UnifiedTreeCore::set_component_device_value(RadixNodeId node_id,
                                                 ComponentType component_type,
                                                 IndexTensor value) {
  if (component_type == BASE_COMPONENT_TYPE) {
    throw std::logic_error("UnifiedTreeCore: the base value is stored by the insert paths");
  }
  UnifiedTreeNode* node = node_by_id(node_id);
  ComponentData& cd = node->component(component_type);
  const auto len = static_cast<std::int64_t>(value.size());
  cd.value = std::move(value);
  auto& host_lru = host_lru_list(component_type);
  if (host_lru.in_list(node)) host_lru.remove_node(node);
  lru_list(component_type).insert_mru(node);
  // A value materialized under lock is protected; the last release moves it
  // to evictable.
  if (cd.lock_ref > 0) {
    component_protected_size_[index_of(component_type)] += len;
  } else {
    component_evictable_size_[index_of(component_type)] += len;
  }
}

const std::optional<IndexTensor>& UnifiedTreeCore::get_component_device_value(
    RadixNodeId node_id, ComponentType component_type) const {
  return node_by_id(node_id)->component(component_type).value;
}

// total_size: (base value tokens, auxiliary value lengths).
std::pair<std::int64_t, std::int64_t> UnifiedTreeCore::total_size() const {
  std::int64_t total = 0;
  std::int64_t total_aux = 0;
  for (const auto& [_, node] : node_arena_) {
    const auto& full_value = node->component(BASE_COMPONENT_TYPE).value;
    if (full_value.has_value()) {
      total += static_cast<std::int64_t>(full_value->size());
    }
    for (const ComponentType ct : component_types_) {
      if (ct == BASE_COMPONENT_TYPE) {
        continue;
      }
      const auto& value = node->component(ct).value;
      if (value.has_value()) {
        total_aux += static_cast<std::int64_t>(value->size());
      }
    }
  }
  return {total, total_aux};
}

}  // namespace qvac_grid::unified_cache
