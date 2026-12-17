#include "qvac_grid/mem_cache/unified_radix_cache.h"
#include "qvac_grid/mem_cache/unified_cache/storage_attachment.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/distributed/rank_consensus_checker.h"

#include <algorithm>
#include <numeric>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <unordered_map>

#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/unified_cache/full_component.h"
#include "qvac_grid/mem_cache/unified_cache/mamba_component.h"
#include "qvac_grid/mem_cache/unified_cache/swa_component.h"
#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"

// The unified radix cache controller for FULL, SWA and MAMBA, any page_size,
// LRU eviction, over UnifiedTreeCore.
//
// The HiCache controller attaches through hicache_attachment.
// Not handled here: buffer mode, retraction backups, the streaming session and
// session refs, the external cache linker, KV events, metrics, shared-memory
// reclaim across pools, the unified_kv SWA ring, and the request-lifecycle
// entry points (caching finished and unfinished requests and the SWA retain
// floor, which the request cache runs).
// The bounded-replay SWA reprefill tail is supplied by the worker's
// PrefixCacheCoverage (replay_tail_tokens) and applied at scheduler
// lookup/scoring boundaries.

namespace qvac_grid {

using unified_cache::BASE_COMPONENT_TYPE;
using unified_cache::CacheAction;
using unified_cache::ComponentFrees;
using unified_cache::ComponentType;
using unified_cache::FreeComponentDeviceSlot;
using unified_cache::FreeDeviceKV;
using unified_cache::FreeDeviceKVFullOnly;
using unified_cache::index_of;
using unified_cache::kNumComponentTypes;
using unified_cache::Tracker;
using unified_cache::UnifiedTreeCore;
using unified_cache::UnifiedTreeNode;

namespace {

std::vector<std::int64_t> to_int64(const std::vector<std::int32_t>& indices) {
  return std::vector<std::int64_t>(indices.begin(), indices.end());
}

}  // namespace

UnifiedRadixCache::AllocatorPort UnifiedRadixCache::swa_allocator_port(
    SWATokenToKVPoolAllocator& allocator) {
  AllocatorPort port;
  SWATokenToKVPoolAllocator* const alloc = &allocator;
  port.free_kv = [alloc](const AllocatorPort::Indices& indices) {
    alloc->free_segment(to_int64(indices), 0);
  };
  port.free_full_kv = [alloc](const AllocatorPort::Indices& indices) {
    alloc->free_full_segment(to_int64(indices), 0);
  };
  port.free_full_attn_kv = [alloc](const AllocatorPort::Indices& indices) {
    alloc->full_attn_allocator().free_segment(to_int64(indices), 0);
  };
  port.free_swa_kv = [alloc](const AllocatorPort::Indices& indices) {
    alloc->free_swa_segment(to_int64(indices), 0);
  };
  port.translate_full_to_swa = [alloc](const AllocatorPort::Indices& indices) {
    const std::vector<std::int64_t> swa = alloc->translate_loc_from_full_to_swa(to_int64(indices));
    return AllocatorPort::Indices(swa.begin(), swa.end());
  };
  port.set_full_to_swa_mapping = [alloc](const AllocatorPort::Indices& full,
                                         const AllocatorPort::Indices& swa) {
    alloc->set_full_to_swa_mapping(to_int64(full), to_int64(swa));
  };
  port.clear_full_to_swa_mapping = [alloc](const AllocatorPort::Indices& full) {
    alloc->clear_full_to_swa_mapping(to_int64(full));
  };
  port.available_size = [alloc] { return alloc->available_size(); };
  port.full_available_size = [alloc] { return alloc->full_available_size(); };
  port.swa_available_size = [alloc] { return alloc->swa_available_size(); };
  port.window_pool_names = alloc->window_pool_names();
  return port;
}

// Build the components tree_components names, then the tree core.
UnifiedRadixCache::UnifiedRadixCache(AllocatorPort allocator, const CacheInitParams& params)
    : allocator_(std::move(allocator)), page_size_(params.page_size),
      disable_(params.disable), checkpoint_grid_(0) {
  if (page_size_ <= 0) {
    throw std::invalid_argument("UnifiedRadixCache: page_size must be positive");
  }
  host_only_mamba_checkpoint_ = params.host_only_mamba_checkpoint;
  tree_components_ = params.tree_components;
  if (tree_components_.empty() || tree_components_.front() != ComponentType::FULL) {
    throw std::invalid_argument("UnifiedRadixCache: tree_components must start with full");
  }
  // One component per entry of tree_components.
  for (const ComponentType ct : tree_components_) {
    if (components_[index_of(ct)] != nullptr) {
      throw std::invalid_argument(std::string("UnifiedRadixCache: duplicate ") +
                                  unified_cache::to_string(ct) + " component");
    }
    std::unique_ptr<unified_cache::TreeComponent> component;
    switch (ct) {
      case ComponentType::FULL:
        component = std::make_unique<unified_cache::FullComponent>(*this, params);
        break;
      case ComponentType::SWA:
        component = std::make_unique<unified_cache::SWAComponent>(*this, params);
        break;
      case ComponentType::MAMBA:
        component = std::make_unique<unified_cache::MambaComponent>(*this, params);
        break;
      default:
        throw std::invalid_argument(std::string("UnifiedRadixCache: no ") +
                                    unified_cache::to_string(ct) + " component");
    }
    components_tuple_.push_back(component.get());
    components_[index_of(ct)] = std::move(component);
  }
  if (supports_mamba()) {
    checkpoint_grid_ = static_cast<unified_cache::MambaComponent&>(
                           *components_[index_of(ComponentType::MAMBA)])
                           .mamba_checkpoint_grid();
  }
  tree_core_ = std::make_unique<UnifiedTreeCore>(params, components_tuple_);
}

UnifiedRadixCache::~UnifiedRadixCache() {
  if (cache_controller_) {
    cache_controller_->synchronize();
    cache_controller_.reset();
    for (auto* component : components_tuple_)
      host_pool_group_->get_entry(component->host_pool_name()).host_evict_fn = {};
  }
}

// ---- match ----

// match_prefix -> tree_core.match_prefix, then the walk's actions (none: a
// split emits only HiCache's write-through relocation) and the components'
// finalize_match_result_in_cache. With the rank consensus checker on, every
// rank must match the same key to the same length.
UnifiedMatchResult UnifiedRadixCache::match_prefix(const std::vector<std::int64_t>& key,
                                                   std::string_view extra_key) {
  const TotalsInvalidator invalidate(*this);  // a match may split a node
  if (!rank_consensus_checker::enabled()) {
    return match_prefix_in_tree(key, extra_key);
  }
  std::uint64_t hash = 14695981039346656037ULL;  // FNV-1a over the key
  for (const std::int64_t token : key) {
    hash = (hash ^ static_cast<std::uint64_t>(token)) * 1099511628211ULL;
  }
  rank_consensus_checker::assert_same("match_prefix called params=key_len=" +
                                      std::to_string(key.size()) +
                                      " key_hash=" + std::to_string(hash) +
                                      " extra_key=" + std::string(extra_key));
  UnifiedMatchResult result = match_prefix_in_tree(key, extra_key);
  rank_consensus_checker::assert_same("match_prefix returns result=full_kv_hit_length=" +
                                      std::to_string(result.full_kv_hit_length));
  return result;
}

UnifiedMatchResult UnifiedRadixCache::match_prefix_in_tree(const std::vector<std::int64_t>& key,
                                                           std::string_view extra_key) {
  if (disable_) {
    UnifiedMatchResult result;
    result.last_node = result.last_host_node = result.best_match_node = root_id();
    return result;
  }
  const MatchPrefixParams params{key, extra_key};
  UnifiedMatchResult result = tree_core_->match_prefix(params);
  apply_cache_actions(result.cache_actions);
  for (unified_cache::TreeComponent* component : components_tuple_) {
    component->finalize_match_result_in_cache(params, result);
  }
  return result;
}

// ---- insert ----

// insert: pump the resumable insert, applying each step's actions at its
// barrier; still-pending actions are drained on abort too.
UnifiedInsertResult UnifiedRadixCache::insert(const std::vector<std::int64_t>& key,
                                              const std::vector<std::int32_t>& value,
                                              std::optional<std::int32_t> mamba_value,
                                              std::int64_t prev_prefix_len,
                                              std::string_view extra_key) {
  InsertParams params;
  params.key = key;
  params.value = value;
  params.extra_key = extra_key;
  params.mamba_value = mamba_value;
  params.prev_prefix_len = prev_prefix_len;
  return insert(params);
}

std::vector<std::int32_t> UnifiedRadixCache::path_device_indices(RadixNodeId node) const {
  return tree_core_->collect_full_device_indices(node, root_id());
}

UnifiedInsertResult UnifiedRadixCache::insert(const InsertParams& params) {
  if (disable_) return UnifiedInsertResult{.last_node = root_id()};
  const TotalsInvalidator invalidate(*this);
  // begin_insert: the key floored to whole pages, the value truncated to it.
  const std::size_t total = params.key.size() / static_cast<std::size_t>(page_size_) *
                            static_cast<std::size_t>(page_size_);
  if (params.value.size() < total) {
    throw std::invalid_argument("UnifiedRadixCache::insert: value shorter than key");
  }
  if (total != 0 && supports_mamba() && !params.mamba_value.has_value()) {
    throw std::invalid_argument(
        "UnifiedRadixCache::insert: mamba_value is required when the cache has a mamba "
        "component");
  }
  if (tree_core_->has_ongoing_insert()) {
    throw std::logic_error("UnifiedRadixCache::insert: re-entrant insert");
  }

  UnifiedInsertResult result;
  try {
    unified_cache::InsertStepResult step = tree_core_->begin_insert(params);
    while (true) {
      apply_cache_actions(step.actions);
      if (step.result.has_value()) {
        result = *step.result;
        break;
      }
      step = tree_core_->resume_insert();
    }
  } catch (...) {
    std::vector<CacheAction> pending = tree_core_->end_insert();
    apply_cache_actions(pending);
    throw;
  }
  std::vector<CacheAction> pending = tree_core_->end_insert();
  apply_cache_actions(pending);
  return result;
}

// Apply and consume one at a time, so a spent action cannot be applied
// twice.
void UnifiedRadixCache::apply_cache_actions(std::vector<CacheAction>& actions) {
  std::size_t consumed = 0;
  try {
    while (consumed < actions.size()) {
      ++consumed;
      apply_cache_action(actions[consumed - 1]);
    }
  } catch (...) {
    actions.erase(actions.begin(), actions.begin() + static_cast<std::ptrdiff_t>(consumed));
    throw;
  }
  actions.clear();
}

// Component actions route to their component; the rest are cache-owned.
void UnifiedRadixCache::apply_cache_action(const CacheAction& action) {
  if (const auto* backup = std::get_if<unified_cache::BackupKV>(&action)) {
    execute_and_commit_kv_backup(*backup);
  } else if (const auto* split = std::get_if<unified_cache::UpdatePendingBackupOnNodeSplit>(&action)) {
    if (split->ack_id) {
      auto pending = ongoing_write_through_.find(*split->ack_id);
      if (pending != ongoing_write_through_.end()) {
        auto& nodes = pending->second.publish_nodes;
        auto old = std::find(nodes.begin(), nodes.end(), split->old_node_id);
        if (old != nodes.end()) {
          const auto pos = nodes.erase(old);
          nodes.insert(pos, {split->new_node_id, split->new_child_node_id});
        }
      }
    }
    // The static FULL component has no additional split action.
  } else if (const auto* cap = std::get_if<unified_cache::MambaEvictExcessPathStates>(&action)) {
    auto* component = static_cast<unified_cache::MambaComponent*>(
        components_[index_of(ComponentType::MAMBA)].get());
    if (!component) throw std::logic_error("Mamba path cap requires a state component");
    auto frees = component->evict_excess_path_states(cap->node_id);
    free_values(frees);
  } else if (const auto component_type = unified_cache::component_action_type(action)) {
    unified_cache::TreeComponent* component = components_[index_of(*component_type)].get();
    if (component == nullptr) {
      throw std::logic_error(std::string("UnifiedRadixCache: no ") +
                             unified_cache::to_string(*component_type) +
                             " component for its action");
    }
    component->apply_component_action(action);
  } else if (const auto* free_kv = std::get_if<FreeDeviceKV>(&action)) {
    // Tree values are page-aligned copies of a KV row: page-exact segments.
    for (const unified_cache::IndexTensor& indices : free_kv->indices) {
      if (allocator_.free_kv) {
        allocator_.free_kv(indices);
      }
    }
  } else if (const auto* full_only = std::get_if<FreeDeviceKVFullOnly>(&action)) {
    // free_full_segment per tensor; only an SWA request (swa_evicted_seqlen >
    // 0) or the SWA component emits it.
    if (!allocator_.free_full_kv) {
      throw std::logic_error(
          "UnifiedRadixCache: FreeDeviceKVFullOnly needs an SWA allocator (free_full_kv)");
    }
    for (const unified_cache::IndexTensor& indices : full_only->indices) {
      allocator_.free_full_kv(indices);
    }
  } else {
    throw std::logic_error("UnifiedRadixCache: unhandled CacheAction");
  }
}

// Per component in first-append order, through FreeComponentDeviceSlot.
void UnifiedRadixCache::free_values(ComponentFrees& device_frees) {
  device_frees.drain(
      [this](unified_cache::ComponentType component_type,
             std::vector<unified_cache::IndexTensor>&& indices) {
        apply_cache_action(FreeComponentDeviceSlot{std::move(indices), component_type});
      });
}

// ---- locks ----

// inc_lock_ref (the session path is pruned).
IncLockRefResult UnifiedRadixCache::inc_lock_ref(
    RadixNodeId node, const std::vector<ComponentType>& skip_lock_components) {
  if (disable_) return {};
  const TotalsInvalidator invalidate(*this);
  return tree_core_->inc_lock_ref(node, skip_lock_components);
}

// dec_lock_ref.
DecLockRefResult UnifiedRadixCache::dec_lock_ref(RadixNodeId node, const DecLockRefParams& params,
                                                 bool skip_swa) {
  if (disable_) return {};
  const TotalsInvalidator invalidate(*this);
  return tree_core_->dec_lock_ref(node, params, skip_swa);
}

TreeLock UnifiedRadixCache::lock(
    RadixNodeId node, const std::vector<unified_cache::ComponentType>& skip_lock_components) {
  return TreeLock{node, inc_lock_ref(node, skip_lock_components).to_dec_params()};
}

void UnifiedRadixCache::unlock(const std::optional<TreeLock>& lock) {
  if (lock) dec_lock_ref(lock->node, lock->receipt, lock->swa_released);
}

void UnifiedRadixCache::release_swa(std::optional<TreeLock>& lock) {
  if (disable_ || !lock || lock->swa_released) return;
  dec_swa_lock_only(lock->node, lock->receipt);
  lock->swa_released = true;
}

// release_swa -> tree_core.dec_swa_lock_only, freeing what the window
// release returns.
void UnifiedRadixCache::dec_swa_lock_only(RadixNodeId node, const DecLockRefParams& params) {
  if (disable_) return;
  const TotalsInvalidator invalidate(*this);
  unified_cache::DecSwaLockOnlyResult result = tree_core_->dec_swa_lock_only(node, params);
  free_values(result.device_frees);
}

bool UnifiedRadixCache::supports_swa() const noexcept {
  return components_[index_of(ComponentType::SWA)] != nullptr;
}

bool UnifiedRadixCache::supports_mamba() const noexcept {
  return components_[index_of(ComponentType::MAMBA)] != nullptr;
}

// The SWA component's window.
std::optional<std::int64_t> UnifiedRadixCache::sliding_window_size() const noexcept {
  const auto& window = components_[index_of(ComponentType::SWA)];
  if (window == nullptr) return std::nullopt;
  return static_cast<const unified_cache::SWAComponent&>(*window).sliding_window_size();
}

// The SWA slot keeps the "swa" sub-pool.
ComponentType UnifiedRadixCache::window_slot_of(std::string_view sub_pool) const {
  for (const std::string& name : window_pool_names()) {
    if (name == sub_pool) return ComponentType::SWA;
  }
  throw std::out_of_range("no window slot keeps sub-pool '" + std::string(sub_pool) + "'");
}

// ---- eviction ----

namespace {

Tracker evict_request_by_type(const EvictParams& params) {
  Tracker request_by_type{};
  request_by_type[index_of(ComponentType::FULL)] = params.num_tokens;
  request_by_type[index_of(ComponentType::SWA)] = params.swa_num_tokens;
  request_by_type[index_of(ComponentType::MAMBA)] = params.mamba_num;
  request_by_type[index_of(ComponentType::C128)] = 0;
  return request_by_type;
}

std::int64_t read_size(const std::function<std::int64_t()>& reader, const char* name) {
  if (!reader) {
    throw std::logic_error(std::string("UnifiedRadixCache: the allocator port has no ") + name);
  }
  return reader();
}

// The rank-consensus records of evict_for_alloc's demand and result.
std::string describe(const KVDemand& demand) {
  std::string out = "full_tokens=" + std::to_string(demand.full_tokens) + " window_tokens={";
  for (const auto& [name, tokens] : demand.window_tokens) {
    out += name + ":" + std::to_string(tokens) + ",";
  }
  return out + "} state_slots=" + std::to_string(demand.state_slots) +
         " request_rows=" + std::to_string(demand.request_rows);
}

std::string describe(const EvictResult& result) {
  return "num_tokens_evicted=" + std::to_string(result.num_tokens_evicted) +
         " swa_num_tokens_evicted=" + std::to_string(result.swa_num_tokens_evicted) +
         " mamba_num_evicted=" + std::to_string(result.mamba_num_evicted);
}

}  // namespace

// With a window pool, the full-attention side; otherwise the single pool.
std::int64_t UnifiedRadixCache::AllocatorPort::owner_available_size() const {
  if (has_window_pool()) return read_size(full_available_size, "full_available_size");
  return read_size(available_size, "available_size");
}

void UnifiedRadixCache::AllocatorPort::evict_to_free_tokens(UnifiedRadixCache* tree_cache,
                                                            std::int64_t num_tokens) const {
  if (tree_cache == nullptr || !tree_cache->supports_prefix_sharing()) return;
  if (has_window_pool()) {
    // Either side falling short asks for the tokens in every pool.
    if (read_size(full_available_size, "full_available_size") < num_tokens ||
        read_size(swa_available_size, "swa_available_size") < num_tokens) {
      tree_cache->evict_for_alloc(KVDemand::same_tokens(window_pool_names, num_tokens));
    }
    return;
  }
  // A single pool asks for its own shortfall.
  if (read_size(available_size, "available_size") < num_tokens) {
    tree_cache->evict_for_alloc(KVDemand{.full_tokens = num_tokens});
  }
}

// evict: no demand, each walk runs to its count.
EvictResult UnifiedRadixCache::evict(const EvictParams& params) {
  const TotalsInvalidator invalidate(*this);
  return evict_with_demand(params, nullptr);
}

// Pools of their own evict their shortfalls. With the rank-consensus checker
// on, every rank must ask the same demand and evict the same counts.
EvictResult UnifiedRadixCache::evict_for_alloc(const KVDemand& demand) {
  const bool consensus = rank_consensus_checker::enabled();
  if (consensus) {
    rank_consensus_checker::assert_same("evict_for_alloc called params=" + describe(demand));
  }
  const EvictResult result = disable_ ? EvictResult{} : evict_pool_shortfalls(demand);
  if (consensus) {
    rank_consensus_checker::assert_same("evict_for_alloc returns result=" + describe(result));
  }
  return result;
}

// evict_pool_shortfalls: the shortfalls are read in tree_components order
// before anything is evicted.
EvictResult UnifiedRadixCache::evict_pool_shortfalls(const KVDemand& demand) {
  const Tracker demand_counts = demand_by_type(demand);
  Tracker shortfall{};
  DemandByType short_demand{};
  bool any_short = false;
  for (const ComponentType ct : tree_components_) {
    const std::size_t i = index_of(ct);
    if (demand_counts[i] <= 0) continue;
    const std::int64_t short_by = demand_counts[i] - pool_available(ct);
    if (short_by <= 0) continue;
    shortfall[i] = short_by;
    short_demand[i] = demand_counts[i];
    any_short = true;
  }
  if (!any_short) return {};
  const TotalsInvalidator invalidate(*this);
  return evict_with_demand(
      EvictParams{.num_tokens = shortfall[index_of(ComponentType::FULL)],
                  .swa_num_tokens = shortfall[index_of(ComponentType::SWA)],
                  .mamba_num = shortfall[index_of(ComponentType::MAMBA)]},
      &short_demand);
}

// Request rows belong to the request table, not the tree.
Tracker UnifiedRadixCache::demand_by_type(const KVDemand& demand) const {
  Tracker request{};
  request[index_of(BASE_COMPONENT_TYPE)] = demand.full_tokens;
  if (supports_mamba()) request[index_of(ComponentType::MAMBA)] = demand.state_slots;
  for (const auto& [name, tokens] : demand.window_tokens) {
    request[index_of(window_slot_of(name))] = tokens;
  }
  return request;
}

std::int64_t UnifiedRadixCache::pool_available(ComponentType component_type) const {
  if (component_type == BASE_COMPONENT_TYPE) return allocator_.owner_available_size();
  if (component_type == ComponentType::SWA && supports_swa()) {
    // The allocator keeps one window, so its window side serves SWA.
    return read_size(allocator_.swa_available_size, "swa_available_size");
  }
  if (component_type == ComponentType::MAMBA && supports_mamba()) {
    return read_size(allocator_.mamba_available_size, "mamba_available_size");
  }
  throw std::invalid_argument(std::string("Unsupported cache component: ") +
                              unified_cache::to_string(component_type));
}

// Finish write-back copies before returning reclaimed capacity.
EvictResult UnifiedRadixCache::evict_with_demand(const EvictParams& params,
                                                 const DemandByType* demand) {
  if (disable_) return {};
  Tracker tracker{};
  const Tracker request_by_type = evict_request_by_type(params);
  evict_components(request_by_type, tracker, demand);
  if (cache_controller_ && tree_core_->is_write_back) writing_check(true);
  // Components the cache does not have count 0.
  return EvictResult{tracker[index_of(BASE_COMPONENT_TYPE)],
                     tracker[index_of(ComponentType::SWA)],
                     tracker[index_of(ComponentType::MAMBA)]};
}

// Walks tree_components in order. target_reached(ct): ct has a demand and
// its pool can serve it now (a FULL-leaf cascade can release MAMBA or SWA
// state directly).
void UnifiedRadixCache::evict_components(const Tracker& request_by_type, Tracker& tracker,
                                         const DemandByType* demand) {
  const auto demand_of = [&](ComponentType ct) -> std::optional<std::int64_t> {
    return demand == nullptr ? std::nullopt : (*demand)[index_of(ct)];
  };
  const auto target_reached = [&](ComponentType ct) {
    const std::optional<std::int64_t> wanted = demand_of(ct);
    return wanted.has_value() && pool_available(ct) >= *wanted;
  };
  for (const ComponentType ct : tree_components_) {
    const std::int64_t request_cnt = request_by_type[index_of(ct)];
    // An allocation-driven FULL request names the allocator's shortfall, not
    // what the walk must free: a reserve clamp or page rounding can hide
    // reclaimed tokens, so the walk runs to the demand; the check after
    // every victim still stops it at the first sufficient one.
    const bool to_target =
        ct == BASE_COMPONENT_TYPE && request_cnt > 0 && demand_of(ct).has_value();
    // A preceding component may have cascade-evicted this one.
    if (target_reached(ct) || (!to_target && tracker[index_of(ct)] >= request_cnt)) {
      continue;
    }
    const std::int64_t walk_quota =
        to_target ? std::max(request_cnt, tracker[index_of(ct)] + full_evictable_size())
                  : request_cnt;
    // Copies and demotes batch in victim order.
    std::vector<RadixNodeId> pending;
    std::int64_t pending_tokens = 0;
    const auto apply = [&](unified_cache::BaseEvictionResult& result) {
      free_values(result.device_frees, result.host_frees);
      for (std::size_t i = 0; i < kNumComponentTypes; ++i) tracker[i] += result.tracker[i];
    };
    const auto demote_queued = [&] {
      if (pending.empty()) return;
      writing_check(true);
      for (auto id : pending) {
        auto result = tree_core_->demote(id);
        apply(result);
      }
      pending.clear();
      pending_tokens = 0;
    };
    // FULL tokens a write-back batch still needs: the walk's remaining count,
    // capped by the demand's remaining shortfall.
    const auto batch_need = [&] {
      if (ct != BASE_COMPONENT_TYPE) return std::int64_t{0};
      auto need = request_cnt - tracker[index_of(ct)];
      if (const auto wanted = demand_of(ct)) need = std::min(need, *wanted - pool_available(ct));
      return std::max<std::int64_t>(need, 0);
    };
    tree_core_->evict_device_start(ct, walk_quota);
    try {
      while (true) {
        // Quotas include queued victims; returned deltas do not.
        auto walk_tracker = tracker;
        walk_tracker[index_of(ct)] += pending_tokens;
        auto step = tree_core_->evict_device_next_node(ct, walk_tracker);
        if (step.mamba_backup_node_id || step.swa_backup_node_id) {
          auto id = step.mamba_backup_node_id ? *step.mamba_backup_node_id : *step.swa_backup_node_id;
          const auto needed = step.mamba_backup_node_id ? 1 : step.swa_backup_num_tokens;
          auto name = components_[index_of(ct)]->host_pool_name();
          if (host_pool_group_->available_size(name) < needed) evict_host(needed, ct);
          backup_node_for_write_back(id);
          step = tree_core_->finish_internal_component_eviction(ct, id);
        }
        apply(step);
        if (!step.node_id) {
          if (!step.made_progress) break;
        } else {
          const auto id = *step.node_id;
          if (!pending.empty() && tree_core_->node_by_id(id)->backuped()) {
            pending.push_back(id);
            pending_tokens += tree_core_->mark_write_back_queued(id);
          } else {
            auto leaf = tree_core_->evict_device_leaf(id, tree_core_->is_write_back);
            apply(leaf);
            if (leaf.backup_kv) {
              auto written = execute_and_commit_kv_backup(*leaf.backup_kv, true);
              if (written == 0 && !pending.empty()) {
                demote_queued();
                written = execute_and_commit_kv_backup(*leaf.backup_kv, true);
              }
              if (written > 0) {
                pending.push_back(id);
                pending_tokens += tree_core_->mark_write_back_queued(
                    id, ongoing_write_through_.at(id).publish_nodes);
              } else {
                auto dropped = tree_core_->drop_subtree_no_host(id);
                apply(dropped);
                if (dropped.is_dropped)
                  std::cerr << "HiCache write_back: KV subtree dropped without backup due to host memory pressure, root node " << id << '\n';
                else
                  std::cerr << "HiCache write_back: backup failed under host memory pressure but locked subtree " << id << " stays device-resident\n";
              }
            }
          }
        }
        if (!pending.empty() && pending_tokens >= batch_need()) demote_queued();
        if (pending.empty() && target_reached(ct)) break;
      }
    } catch (...) {
      try { demote_queued(); }
      catch (...) { tree_core_->evict_device_end(ct); throw; }
      tree_core_->evict_device_end(ct);
      throw;
    }
    try { demote_queued(); }
    catch (...) { tree_core_->evict_device_end(ct); throw; }
    tree_core_->evict_device_end(ct);
  }
}

// ---- sizes ----

std::int64_t UnifiedRadixCache::full_evictable_size() const {
  return tree_core_->component_evictable_size(ComponentType::FULL);
}
std::int64_t UnifiedRadixCache::full_protected_size() const {
  return tree_core_->component_protected_size(ComponentType::FULL);
}
std::int64_t UnifiedRadixCache::swa_evictable_size() const {
  return tree_core_->component_evictable_size(ComponentType::SWA);
}
std::int64_t UnifiedRadixCache::swa_protected_size() const {
  return tree_core_->component_protected_size(ComponentType::SWA);
}
std::int64_t UnifiedRadixCache::mamba_evictable_size() const {
  return tree_core_->component_evictable_size(ComponentType::MAMBA);
}
std::int64_t UnifiedRadixCache::mamba_protected_size() const {
  return tree_core_->component_protected_size(ComponentType::MAMBA);
}

// The tree core's total_size, one walk per tree state.
const std::pair<std::int64_t, std::int64_t>& UnifiedRadixCache::totals() const {
  if (!total_size_.has_value()) {
    total_size_ = tree_core_->total_size();
  }
  return *total_size_;
}

std::int64_t UnifiedRadixCache::total_size() const { return totals().first; }

std::int64_t UnifiedRadixCache::total_aux_size() const { return totals().second; }

// Finish transfers before resetting pools. The scheduler's flush_cache calls
// this only after all requests have retired.
bool UnifiedRadixCache::reset() {
  const TotalsInvalidator invalidate(*this);
  if (cache_controller_) {
    // An idle scheduler can still own the final request's asynchronous
    // backup/load receipts. Drain their existing completion paths before
    // inspecting locks; these receipts themselves pin tree components.
    writing_check(true);
    ready_to_load_host_cache();
    cache_controller_->synchronize();
    loading_check(cache_controller_->ack_load_queue().size());
    // Storage operations are dropped with the controller's queues below.
    if (!ongoing_write_through_.empty() || !ongoing_load_back_.empty())
      throw std::logic_error("HiCache reset left an unacknowledged transfer");
  }
  bool locked = false;
  tree_core_->for_each_node([&](const UnifiedTreeNode& node) {
    if (&node != tree_core_->root_node && tree_core_->any_component_locked(node)) {
      locked = true;
    }
  });
  if (locked) {
    return false;
  }
  if (cache_controller_) {
    // Stops the storage workers first; acknowledgements they still owed are
    // dropped with the host pools, so their host locks go with the tree.
    cache_controller_->reset();
    ongoing_backup_.clear();
    // The prefetch state goes with the host pools and their locks.
    ongoing_prefetch_.clear();
    ongoing_prefetch_index_.clear();
    prefetch_loaded_tokens_by_reqid_.clear();
    prefetch_loaded_storage_start_by_reqid_.clear();
    storage_prefetch_wait_.clear();
    storage_prefetch_retries_.clear();
    host_pool_group_->clear();
  }
  tree_core_->reset();
  return true;
}

// ---- HiCache CPU tier: controller ownership ----

void UnifiedRadixCache::init_hicache(std::unique_ptr<HiCacheControllerInterface> controller,
                                     const std::string& write_policy) {
  init_hicache(std::move(controller), write_policy, hicache_sync_);
}

void UnifiedRadixCache::set_hicache_event_sync(HiCacheEventSync sync) {
  if (node_count() != 1 || transfers_in_flight())
    throw std::logic_error("HiCache CPU group must bind before inserting prefixes");
  if (sync.tp_world_size < 1 || sync.pp_size < 1 || sync.pp_rank < 0 || sync.pp_rank >= sync.pp_size)
    throw std::invalid_argument("HiCache synchronization has an invalid parallel layout");
  if ((sync.tp_world_size > 1 || sync.pp_size > 1) && !sync.all_reduce)
    throw std::invalid_argument("HiCache parallel synchronization requires the CPU group reduction");
  if (sync.pp_size > 1 && !sync.bound_async_work)
    throw std::invalid_argument("HiCache pipeline synchronization requires the async send window");
  hicache_sync_ = std::move(sync);
}

void UnifiedRadixCache::init_hicache(std::unique_ptr<HiCacheControllerInterface> controller,
                                     const std::string& write_policy, HiCacheEventSync sync) {
  if (cache_controller_ || node_count() != 1 || !controller || !controller->host_pool_group())
    throw std::invalid_argument("HiCache must attach one controller before inserting prefixes");
  if (write_policy != "write_through" && write_policy != "write_through_selective" &&
      write_policy != "write_back")
    throw std::invalid_argument("Invalid HiCache write policy: " + write_policy);
  auto group = controller->host_pool_group();
  // Validate every entry before installing callbacks which borrow this cache.
  for (auto* component : components_tuple_) group->get_entry(component->host_pool_name());
  set_hicache_event_sync(std::move(sync));
  cache_controller_ = std::move(controller);
  host_pool_group_ = std::move(group);
  for (auto* component : components_tuple_) {
    const auto ct = component->component_type();
    host_pool_group_->get_entry(component->host_pool_name()).host_evict_fn =
        [this, ct](std::int64_t count) { evict_host(count, ct); };
  }
  tree_core_->enable_hicache = true;
  tree_core_->has_swa_host_pool = supports_swa();
  set_write_policy(write_policy);
  storage_attachment_ = std::make_unique<unified_cache::StorageAttachment>(*this);
}

void UnifiedRadixCache::set_write_policy(const std::string& write_policy) {
  tree_core_->write_through_threshold = write_policy == "write_through" ? 1 : 2;
  tree_core_->is_write_back = write_policy == "write_back";
}

std::pair<bool, std::string> UnifiedRadixCache::attach_storage_backend(
    const std::string& storage_backend, const std::optional<std::string>& extra_config_json,
    const std::optional<std::string>& served_model_name, const std::optional<std::string>& prefetch_policy,
    const std::optional<std::string>& write_policy) {
  if (!storage_attachment_) return {false, "HiCache is not initialized."};
  const TotalsInvalidator invalidate(*this);
  return storage_attachment_->attach(storage_backend, extra_config_json, served_model_name,
                                     prefetch_policy, write_policy);
}

std::pair<bool, std::string> UnifiedRadixCache::detach_storage_backend() {
  if (!storage_attachment_) return {false, "HiCache is not initialized."};
  const TotalsInvalidator invalidate(*this);
  return storage_attachment_->detach();
}

void UnifiedRadixCache::shutdown_storage_backend() {
  if (storage_attachment_) storage_attachment_->shutdown();
}

bool UnifiedRadixCache::clear_storage_backend() {
  if (!storage_attachment_) return false;
  return storage_attachment_->clear();
}

void UnifiedRadixCache::drain_host_frees(unified_cache::HostComponentFrees& frees) {
  frees.drain([this](ComponentType ct, std::vector<unified_cache::HostIndexTensor>&& values) {
    components_[index_of(ct)]->free_host_values(std::move(values));
  });
}

void UnifiedRadixCache::free_values(ComponentFrees& device_frees,
                                    unified_cache::HostComponentFrees& host_frees) {
  // Host ownership must also drain if a device callback throws. Such
  // allocator failures are fatal, not retryable actions.
  try { free_values(device_frees); }
  catch (...) { drain_host_frees(host_frees); throw; }
  drain_host_frees(host_frees);
}

std::int64_t UnifiedRadixCache::evict_host(std::int64_t count, ComponentType ct) {
  if (!cache_controller_) return 0;
  const TotalsInvalidator invalidate(*this);
  auto result = tree_core_->drive_host_eviction(ct, count);
  free_values(result.device_frees, result.host_frees);
  return result.tracker[index_of(ct)];
}

namespace {
// Value descriptors are flattened for the controller then copied back before
// the tree commit.
std::vector<PoolTransfer> flatten_transfers(const unified_cache::ComponentTransfers& transfers) {
  std::vector<PoolTransfer> result;
  for (const auto& [ct, values] : transfers) result.insert(result.end(), values.begin(), values.end());
  return result;
}
void resolve_transfers(unified_cache::ComponentTransfers& transfers,
                       const std::vector<PoolTransfer>& resolved) {
  std::size_t i = 0;
  for (auto& [ct, values] : transfers) for (auto& value : values) value = resolved.at(i++);
}
}

void UnifiedRadixCache::register_sidecar_pool(SidecarPoolSpec spec) {
  sidecar_pool_specs_.push_back(std::move(spec));
}

std::vector<PoolTransfer> UnifiedRadixCache::build_sidecar_transfers(
    unified_cache::CacheTransferPhase phase, const PoolTransfer& kv,
    const unified_cache::ComponentTransfers& components) const {
  std::vector<PoolTransfer> transfers;
  if (sidecar_pool_specs_.empty()) return transfers;
  const auto sources = flatten_transfers(components);
  for (const auto& spec : sidecar_pool_specs_) {
    const auto source = spec.indices_from_pool == "kv"
        ? std::optional<PoolTransfer>{kv}
        : merge_source_transfers(sources, spec.indices_from_pool);
    if (!source) continue;
    const auto& indices = phase == unified_cache::CacheTransferPhase::BACKUP_HOST
        ? source->device_indices : source->host_indices;
    // Prefetch staging is allocated at hit time, so a prefetch sidecar
    // resolves its indices from its source then, whatever the source.
    const bool deferred = phase == unified_cache::CacheTransferPhase::PREFETCH;
    if ((!indices || indices->empty()) && !deferred) continue;
    transfers.push_back({spec.pool_name, {}, {}, spec.indices_from_pool,
                         source->keys, spec.hit_policy});
  }
  return transfers;
}

std::int64_t UnifiedRadixCache::execute_and_commit_kv_backup(
    const unified_cache::BackupKV& action, bool write_back) {
  if (!cache_controller_) throw std::logic_error("HiCache backup requires a controller");
  std::int64_t written = 0;
  for (auto id : action.node_ids) {
    auto [device, components] = tree_core_->build_backup_spec(id);
    if (device->empty() && components.empty()) continue;
    const auto& anchor = host_pool_group_->get_entry();
    if (!anchor.host_pool->shared_allocation_domain() || !anchor.host_evict_fn) {
      const auto needed = static_cast<std::int64_t>(device->size()) - host_pool_group_->available_size();
      if (needed > 0 && evict_host(needed) < needed) return 0;
    }
    auto extras = flatten_transfers(components);
    const auto sidecars = build_sidecar_transfers(
        unified_cache::CacheTransferPhase::BACKUP_HOST, {"kv", {}, device, {}}, components);
    extras.insert(extras.end(), sidecars.begin(), sidecars.end());
    auto host = cache_controller_->write(device, {}, id, extras, false);
    if (!host) return 0;
    resolve_transfers(components, extras);
    tree_core_->commit_backup(id, host, components);
    std::optional<DecLockRefParams> lock;
    if (!write_back) lock = inc_lock_ref(id).to_dec_params();
    std::vector<RadixNodeId> publish;
    for (const auto& extra : extras) if (extra.nodes_to_load)
      for (auto node : *extra.nodes_to_load)
        if (std::find(publish.begin(), publish.end(), node) == publish.end()) publish.push_back(node);
    if (std::find(publish.begin(), publish.end(), id) == publish.end()) publish.push_back(id);
    publish = tree_core_->mark_write_through_pending(publish, id);
    ongoing_write_through_.insert_or_assign(id, OngoingWriteThrough{id, std::move(lock), std::move(publish)});
    written = static_cast<std::int64_t>(host->size());
  }
  return written;
}

bool UnifiedRadixCache::backup_node_for_write_back(RadixNodeId node) {
  if (!ongoing_write_through_.empty()) writing_check(true);
  unified_cache::BackupKV action;
  action.node_ids = {node};
  if (execute_and_commit_kv_backup(action, true) == 0) return false;
  writing_check(true);
  return true;
}

void UnifiedRadixCache::finish_write_through_ack(RadixNodeId id) {
  auto pending = ongoing_write_through_.find(id);
  if (pending == ongoing_write_through_.end())
    throw std::logic_error("HiCache acknowledgement has no pending backup");
  auto receipt = std::move(pending->second);
  ongoing_write_through_.erase(pending);
  tree_core_->finish_write_through(receipt.publish_nodes, id);
  if (receipt.lock) dec_lock_ref(receipt.node, *receipt.lock);
  // Back up each fragment: after a split the lock node holds only the
  // suffix; the prefix fragment must be persisted as well.
  if (enable_storage_)
    for (auto node : receipt.publish_nodes) write_backup_storage(node);
}

void UnifiedRadixCache::append_host_mem_release(HostIndices host_indices,
                                                std::span<const PoolTransfer> extra_pools) {
  controller_storage().append_host_mem_release(std::move(host_indices), extra_pools);
}

std::string UnifiedRadixCache::storage_backend_type() const {
  auto* storage = cache_controller_ ? cache_controller_->storage() : nullptr;
  if (!enable_storage_ || !storage || !storage->storage_backend()) return {};
  return std::string(storage->storage_backend()->type_name());
}

CacheControllerStorage& UnifiedRadixCache::controller_storage() const {
  auto* storage = cache_controller_ ? cache_controller_->storage() : nullptr;
  if (!storage || !storage->enable_storage())
    throw std::logic_error("HiCache storage requires an attached controller storage backend");
  return *storage;
}

void UnifiedRadixCache::apply_storage_runtime_config(const StorageRuntimeConfig& config) {
  if (config.enable_storage) {
    (void)controller_storage();
    // FULL, SWA and Mamba carry their own storage phases; sidecars derive
    // theirs.
    for (auto* component : components_tuple_) {
      const auto ct = component->component_type();
      if (ct != unified_cache::BASE_COMPONENT_TYPE && ct != ComponentType::MAMBA &&
          ct != ComponentType::SWA)
        throw std::invalid_argument("HiCache storage is not implemented for the auxiliary cache component");
    }
    if (!enable_storage_) {
      const auto filled = tree_core_->backfill_missing_hash_values();
      if (filled)
        std::cerr << "HiCache: Hashed " << filled << " radix nodes that predate the storage backend.\n";
    }
  }
  enable_storage_ = config.enable_storage;
  tree_core_->enable_storage = config.enable_storage;
  storage_runtime_config_ = config;
}

void UnifiedRadixCache::write_backup_storage(RadixNodeId node_id) {
  if (!enable_storage_ || !cache_controller_) return;
  auto spec = tree_core_->build_storage_backup_spec(
      node_id, storage_runtime_config_.hicache_storage_pass_prefix_keys);
  if (!spec) return;
  PoolTransfer kv{"kv", spec->host_value, {}, {}, spec->hash_value};
  auto aux = flatten_transfers(spec->comp_xfers);
  const auto sidecars = build_sidecar_transfers(
      unified_cache::CacheTransferPhase::BACKUP_STORAGE, kv, spec->comp_xfers);
  aux.insert(aux.end(), sidecars.begin(), sidecars.end());
  const auto requested = static_cast<std::int64_t>(spec->hash_value.size()) * page_size_;
  const auto id = controller_storage().write_storage(
      spec->host_value, std::move(spec->token_ids), spec->hash_value, std::move(spec->prefix_keys),
      aux.empty() ? std::nullopt : std::optional<std::vector<PoolTransfer>>(std::move(aux)));
  ongoing_backup_.insert_or_assign(
      id, OngoingBackup{node_id, tree_core_->inc_host_lock_ref(node_id).to_dec_params(), requested});
}

void UnifiedRadixCache::raise_if_storage_workers_died() const {
  const auto dead = controller_storage().dead_storage_workers();
  if (dead.empty()) return;
  std::string names;
  for (const auto& name : dead) names += (names.empty() ? "" : ", ") + name;
  throw std::runtime_error("HiCache storage worker thread(s) exited on this rank: " + names);
}

// Each rank consumes exactly the rank-agreed count of every queue (blocking
// until it has arrived). A negative count means the local detach drain:
// everything queued, without a cross-rank MIN.
void UnifiedRadixCache::drain_storage_control_queues_impl(
    const std::vector<std::int64_t>& sizes, const std::vector<std::string>& extra_pool_names,
    CacheControllerStorage* storage) {
  auto& cc = storage ? *storage : controller_storage();
  auto drain = [](auto& queue, std::int64_t n) {
    std::vector<std::decay_t<decltype(*queue.get(std::chrono::milliseconds(0)))>> items;
    if (n < 0) {
      while (auto item = queue.get(std::chrono::milliseconds(0))) items.push_back(std::move(*item));
      return items;
    }
    while (static_cast<std::int64_t>(items.size()) < n)
      if (auto item = queue.get(std::chrono::milliseconds(1000))) items.push_back(std::move(*item));
    return items;
  };
  const auto n_storage_hit = sizes.at(0), n_ack_prefetch = sizes.at(1);
  const auto n_backup = sizes.at(2), n_release = sizes.at(3);
  if (n_storage_hit > 0) drain_and_alloc_storage_hit(n_storage_hit);
  if (n_ack_prefetch > 0) drain_ack_prefetch(n_ack_prefetch);
  // Backup acks: one MIN agrees each operation's written prefix.
  auto acked = drain(cc.ack_backup_queue(), n_backup);
  if (!acked.empty()) {
    std::vector<std::optional<std::int64_t>> requested;
    std::vector<std::int64_t> written;
    for (const auto& op : acked) {
      auto it = ongoing_backup_.find(op->id);
      requested.push_back(it == ongoing_backup_.end() ? std::nullopt
                                                     : std::optional<std::int64_t>(it->second.requested_tokens));
      const auto req = requested.back().value_or(0);
      // Not the KV writer (replicated KV): this rank vouches for the span.
      written.push_back(cc.backup_skip() ? req : std::min(op->completed_tokens.load(), req));
    }
    if (n_backup >= 0) all_reduce_hicache(written);
    for (std::size_t i = 0; i < acked.size(); ++i) {
      const auto done = written[i];
      if (requested[i] && !(0 <= done && done <= *requested[i] && done % page_size_ == 0))
        throw std::runtime_error("HiCache storage backup operation " + std::to_string(acked[i]->id) +
                                 " reported " + std::to_string(done) + " written tokens of " +
                                 std::to_string(*requested[i]) + " (page size " +
                                 std::to_string(page_size_) + ")");
      // Backup acked: release the host lock; a shortfall is not retried.
      auto it = ongoing_backup_.find(acked[i]->id);
      if (it != ongoing_backup_.end()) {
        const auto entry = it->second;
        ongoing_backup_.erase(it);
        tree_core_->dec_host_lock_ref(entry.node, entry.host_lock);
      }
      if (requested[i] && done < *requested[i])
        std::cerr << "HiCache storage backup operation " << acked[i]->id << " wrote " << done << " of "
                  << *requested[i] << " tokens; the tail stays un-backed until a later write-through "
                  << "covers it.\n";
    }
  }
  auto release = [&](StorageQueue<HostIndices>& queue, std::int64_t n,
                     const std::optional<std::string>& pool) {
    auto indices = std::make_shared<std::vector<std::int64_t>>();
    for (const auto& page : drain(queue, n))
      if (page) indices->insert(indices->end(), page->begin(), page->end());
    if (!indices->empty()) host_pool_group_->free(std::move(indices), pool);
  };
  release(cc.host_mem_release_queue(), n_release, std::nullopt);
  for (std::size_t i = 0; i < extra_pool_names.size(); ++i) {
    auto it = cc.extra_host_mem_release_queues().find(extra_pool_names[i]);
    if (it != cc.extra_host_mem_release_queues().end())
      release(it->second, sizes.at(4 + i), extra_pool_names[i]);
  }
}

// The detach / shutdown drain. The hit queue is skipped (it would allocate
// host pages for a prefetch that can no longer complete); backup acks and
// releases drain whole, with no collective.
void UnifiedRadixCache::drain_storage_control_queues_local() {
  auto* cc = cache_controller_ ? cache_controller_->storage() : nullptr;
  if (!cc) return;
  std::vector<std::string> names;
  std::vector<std::int64_t> sizes{0, 0, -1, -1};
  for (const auto& [name, queue] : cc->extra_host_mem_release_queues()) {
    names.push_back(name);
    sizes.push_back(-1);
  }
  drain_storage_control_queues_impl(sizes, names, cc);
}

void UnifiedRadixCache::flush_pending_backups() {
  if (cache_controller_) cache_controller_->start_writing();
}

std::size_t UnifiedRadixCache::count_ready_acks(const std::deque<HiCacheAck>& queue) {
  std::size_t count = 0;
  for (const auto& ack : queue) {
    if (!ack.finish_event->query()) break;
    ++count;
  }
  return count;
}

void UnifiedRadixCache::all_reduce_hicache(std::span<std::int64_t> values) const {
  if (hicache_sync_.all_reduce) hicache_sync_.all_reduce(values);
}

UnifiedRadixCache::HiCacheReadyCounts UnifiedRadixCache::sync_hicache_ready_counts() {
  // Nonzero PP stages contribute zero placeholders shaped like PP0's, then
  // receive PP0's reduced result in place.
  HiCacheReadyCounts result;
  CacheControllerStorage* storage = enable_storage_ ? &controller_storage() : nullptr;
  if (storage)
    for (const auto& [name, queue] : storage->extra_host_mem_release_queues())
      result.extra_pool_names.push_back(name);
  const auto digest = static_cast<std::int64_t>(hicache_sync_digest());
  const std::size_t n_storage = storage ? 4 + result.extra_pool_names.size() : 0;
  std::vector<std::int64_t> counts(2 + n_storage + 2, 0);
  counts[counts.size() - 2] = digest;
  counts[counts.size() - 1] = -digest;
  if (cache_controller_ && hicache_sync_.pp_rank == 0) {
    counts[0] = static_cast<std::int64_t>(count_ready_acks(cache_controller_->ack_write_queue()));
    counts[1] = static_cast<std::int64_t>(count_ready_acks(cache_controller_->ack_load_queue()));
    if (storage) {
      counts[2] = static_cast<std::int64_t>(storage->prefetch_hit_queue().qsize());
      counts[3] = static_cast<std::int64_t>(storage->ack_prefetch_queue().qsize());
      counts[4] = static_cast<std::int64_t>(storage->ack_backup_queue().qsize());
      counts[5] = static_cast<std::int64_t>(storage->host_mem_release_queue().qsize());
      for (std::size_t i = 0; i < result.extra_pool_names.size(); ++i)
        counts[6 + i] = static_cast<std::int64_t>(
            storage->extra_host_mem_release_queues().at(result.extra_pool_names[i]).qsize());
    }
  }
  all_reduce_hicache(counts);
  if (counts[counts.size() - 2] != digest || counts[counts.size() - 1] != -digest)
    throw std::runtime_error(
        "HiCache sync digest (write_back duplicate-reclaim victims, live prefetches) diverged "
        "across PP/TP ranks");
  for (std::size_t i = 0; i + 2 < counts.size(); ++i)
    if (counts[i] < 0) throw std::logic_error("HiCache reduction returned a negative count");
  result.writes = static_cast<std::size_t>(counts[0]);
  result.loads = static_cast<std::size_t>(counts[1]);
  result.storage_queue_sizes.assign(counts.begin() + 2, counts.end() - 2);
  return result;
}

void UnifiedRadixCache::check_hicache_events() {
  if (!cache_controller_) return;
  if (enable_storage_) raise_if_storage_workers_died();
  if (hicache_sync_.bound_async_work) hicache_sync_.bound_async_work();
  flush_pending_backups();
  const auto counts = sync_hicache_ready_counts();
  writing_check(false, counts.writes);
  loading_check(counts.loads);
  if (enable_storage_ && !counts.storage_queue_sizes.empty())
    drain_storage_control_queues_impl(counts.storage_queue_sizes, counts.extra_pool_names);
  // After the drain: a prefetch it retired is not voted on.
  if (enable_storage_) vote_prefetch_deadlines();
}

void UnifiedRadixCache::writing_check(bool write_back, std::optional<std::size_t> finish_count) {
  if (!cache_controller_) return;
  const TotalsInvalidator invalidate(*this);
  auto& queue = cache_controller_->ack_write_queue();
  if (write_back) { flush_pending_backups(); finish_count = queue.size(); }
  if (!finish_count) {
    std::array<std::int64_t, 1> count{
        hicache_sync_.pp_rank == 0 ? static_cast<std::int64_t>(count_ready_acks(queue)) : 0};
    all_reduce_hicache(count);
    if (count[0] < 0) throw std::logic_error("HiCache reduction returned a negative acknowledgement count");
    finish_count = static_cast<std::size_t>(count[0]);
  }
  if (*finish_count > queue.size()) throw std::logic_error("HiCache write acknowledgement count exceeds queue");
  for (std::size_t i = 0; i < *finish_count; ++i) {
    auto ack = std::move(queue.front());
    queue.pop_front();
    ack.finish_event->synchronize();
    for (auto id : ack.node_ids) {
      if (!write_back || ongoing_write_through_.contains(id)) finish_write_through_ack(id);
    }
  }
  if (write_back && !ongoing_write_through_.empty())
    throw std::logic_error("HiCache blocking drain left an unacknowledged backup");
}

bool UnifiedRadixCache::transfers_in_flight() const {
  return !ongoing_write_through_.empty() || !ongoing_load_back_.empty() ||
         !ongoing_backup_.empty() || !ongoing_prefetch_.empty();
}

bool UnifiedRadixCache::load_back(RadixNodeId id, std::optional<std::int64_t> quota,
                                 HybridCacheRequest* req) {
  if (!cache_controller_) return false;
  const TotalsInvalidator invalidate(*this);
  const auto host_lock = tree_core_->inc_host_lock_ref(id).to_dec_params();
  const auto locked = inc_lock_ref(id);
  const auto ancestor_lock = locked.to_dec_params();
  std::array<unified_cache::PrepareLoadBackResult, unified_cache::kNumComponentTypes> preps;
  for (auto* comp : components_tuple_)
    preps[index_of(comp->component_type())] = comp->prepare_load_back(id, req);
  bool success = false;
  try {
    success = load_back_transfers(id, quota,
        req && req->mamba >= 0 ? std::optional{req->mamba} : std::nullopt,
        locked, ancestor_lock, host_lock);
  } catch (...) {
    for (auto* comp : components_tuple_)
      comp->finalize_load_back(req, preps[index_of(comp->component_type())], false);
    throw;
  }
  for (auto* comp : components_tuple_)
    comp->finalize_load_back(req, preps[index_of(comp->component_type())], success);
  return success;
}

bool UnifiedRadixCache::load_back_transfers(RadixNodeId id, std::optional<std::int64_t> quota,
    std::optional<std::int32_t> mamba_pool_idx, const IncLockRefResult& locked,
    const DecLockRefParams& ancestor_lock, const DecLockRefParams& host_lock) {
  auto [kv, components] = tree_core_->build_load_back_spec(id, mamba_pool_idx);
  const auto tokens = static_cast<std::int64_t>(kv.host_indices->size());
  if ((tokens < 10 && components.empty()) || (quota && tokens + locked.delta.value_or(0) > *quota)) {
    dec_lock_ref(id, ancestor_lock);
    tree_core_->dec_host_lock_ref(id, host_lock);
    return false;
  }
  // Only the token pool's rows are checked here; side allocators resolve
  // their own shortfalls in HybridCacheController::load.
  if (pool_available(BASE_COMPONENT_TYPE) < tokens)
    evict_for_alloc(KVDemand{.full_tokens = tokens});
  if (pool_available(BASE_COMPONENT_TYPE) < tokens) {
    dec_lock_ref(id, ancestor_lock);
    tree_core_->dec_host_lock_ref(id, host_lock);
    return false;
  }
  auto extras = flatten_transfers(components);
  const auto sidecars = build_sidecar_transfers(
      unified_cache::CacheTransferPhase::LOAD_BACK, kv, components);
  extras.insert(extras.end(), sidecars.begin(), sidecars.end());
  auto device = cache_controller_->load(kv.host_indices, {}, id, extras);
  dec_lock_ref(id, ancestor_lock);
  if (!device) {
    tree_core_->dec_host_lock_ref(id, host_lock);
    return false;
  }
  resolve_transfers(components, extras);
  auto actions = tree_core_->commit_load_back(id, device, kv, components);
  apply_cache_actions(actions);
  auto& pending = ongoing_load_back_[id];
  if (!host_only_mamba_checkpoint_ && !pending.empty())
    throw std::logic_error("HiCache load anchor already has an outstanding receipt");
  pending.push_back({id, inc_lock_ref(id).to_dec_params(), host_lock});
  return true;
}

std::optional<std::pair<std::int64_t, RadixNodeId>> UnifiedRadixCache::init_load_back(
    const InitLoadBackParams& params) {
  if (!params.req || !params.req->last_node)
    throw std::invalid_argument("HiCache load-back requires a matched request");
  auto& req = *params.req;
  const auto anchor = params.best_match_node;
  const auto previous = *req.last_node;
  const auto* node = tree_core_->find_node(anchor);
  if (!node) throw std::invalid_argument("HiCache load-back anchor is missing");
  const auto& full = node->component(BASE_COMPONENT_TYPE);
  if (!full.value || params.host_hit_length > 0 || req.mamba_host_hit_length > 0 ||
      std::any_of(req.window_host_hit_lengths.begin(), req.window_host_hit_lengths.end(),
                  [](auto n) { return n > 0; })) {
    if (host_only_mamba_checkpoint_ && ongoing_load_back_.contains(anchor)) return {};
    if (load_back(anchor, params.mem_quota, &req)) {
      const auto indices = tree_core_->collect_full_device_indices(anchor, previous);
      if (!indices.empty()) return std::pair{static_cast<std::int64_t>(indices.size()), anchor};
    }
  }
  return std::pair{std::int64_t{0}, previous};
}

std::vector<std::int32_t> UnifiedRadixCache::collect_full_device_indices(
    RadixNodeId node, RadixNodeId ancestor) const {
  return tree_core_->collect_full_device_indices(node, ancestor);
}

int UnifiedRadixCache::ready_to_load_host_cache() {
  return cache_controller_ ? cache_controller_->start_loading() : -1;
}

bool UnifiedRadixCache::is_load_back_event_done(int consumer_index) const {
  if (consumer_index < 0 || !cache_controller_) return true;
  return cache_controller_->layer_done_counter().event(consumer_index).finish_event()->query();
}

bool UnifiedRadixCache::has_free_load_back_slot() const {
  return !cache_controller_ || cache_controller_->ack_load_queue().size() < LayerDoneCounter::num_counters;
}

LayerDoneCounter* UnifiedRadixCache::layer_done_counter() const {
  return cache_controller_ ? &cache_controller_->layer_done_counter() : nullptr;
}

void UnifiedRadixCache::loading_check(std::optional<std::size_t> finish_count) {
  if (!cache_controller_) return;
  const TotalsInvalidator invalidate(*this);
  auto& queue = cache_controller_->ack_load_queue();
  if (!finish_count) {
    const auto digest = static_cast<std::int64_t>(tree_core_->write_back_duplicate_reclaim_digest);
    std::array<std::int64_t, 3> counts{
        hicache_sync_.pp_rank == 0 ? static_cast<std::int64_t>(count_ready_acks(queue)) : 0,
        digest, -digest};
    all_reduce_hicache(counts);
    if (counts[1] != -counts[2])
      throw std::runtime_error("write_back duplicate-reclaim victims diverged across TP ranks");
    if (counts[0] < 0) throw std::logic_error("HiCache reduction returned a negative acknowledgement count");
    finish_count = static_cast<std::size_t>(counts[0]);
  }
  if (*finish_count > queue.size()) throw std::logic_error("HiCache load acknowledgement count exceeds queue");
  for (std::size_t i = 0; i < *finish_count; ++i) {
    auto ack = std::move(queue.front());
    queue.pop_front();
    ack.finish_event->synchronize();
    for (auto id : ack.node_ids) {
      auto pending = ongoing_load_back_.find(id);
      if (pending == ongoing_load_back_.end() || pending->second.empty())
        throw std::logic_error("HiCache acknowledgement has no pending load");
      auto receipt = std::move(pending->second.front());
      pending->second.pop_front();
      if (pending->second.empty()) ongoing_load_back_.erase(pending);
      dec_lock_ref(receipt.node, receipt.device_lock);
      tree_core_->dec_host_lock_ref(receipt.node, receipt.host_lock);
      tree_core_->finish_load_back(receipt.node);
    }
  }
}

// ---- introspection ----

RadixNodeId UnifiedRadixCache::root_id() const { return tree_core_->root_node->id; }

bool UnifiedRadixCache::contains(RadixNodeId node) const {
  return tree_core_->find_node(node) != nullptr;
}

std::size_t UnifiedRadixCache::node_count() const { return tree_core_->node_count(); }

std::vector<std::size_t> UnifiedRadixCache::dfs_weight_order(
    const std::vector<RadixNodeId>& nodes) const {
  std::unordered_map<RadixNodeId, std::vector<std::size_t>> rows;
  std::unordered_map<RadixNodeId, std::size_t> weights;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    rows[nodes[i]].push_back(i);
    for (auto *node = tree_core_->node_by_id(nodes[i]); node; node = node->parent)
      ++weights[node->id];
  }
  std::vector<std::size_t> order;
  std::vector<std::pair<const UnifiedTreeNode*, bool>> stack{{tree_core_->root_node, false}};
  while (!stack.empty()) {
    const auto [node, visited] = stack.back(); stack.pop_back();
    if (visited) {
      const auto &indices = rows[node->id];
      order.insert(order.end(), indices.begin(), indices.end());
      continue;
    }
    std::vector<const UnifiedTreeNode*> children;
    for (const auto &[key, child] : node->children)
      if (weights[child->id]) children.push_back(child);
    std::sort(children.begin(), children.end(), [&](auto *a, auto *b) {
      return weights[a->id] != weights[b->id] ? weights[a->id] > weights[b->id]
          : a->schedule_edge_order < b->schedule_edge_order;
    });
    stack.emplace_back(node, true);
    for (auto it = children.rbegin(); it != children.rend(); ++it) stack.emplace_back(*it, false);
  }
  return order;
}

UnifiedRadixNodeView UnifiedRadixCache::node_view(RadixNodeId node_id) const {
  const UnifiedTreeNode* node = tree_core_->node_by_id(node_id);
  UnifiedRadixNodeView view;
  view.id = node->id;
  if (node->parent != nullptr) {
    view.parent = node->parent->id;
  }
  if (node->has_extra) {
    view.extra_key = node->extra;
  }
  view.key = node->key;
  view.full_value = node->component(ComponentType::FULL).value;
  view.swa_value = node->component(ComponentType::SWA).value;
  const auto& mamba = node->component(ComponentType::MAMBA).value;
  if (mamba.has_value() && !mamba->empty()) {
    view.mamba_value = mamba->front();
  }
  view.full_lock_ref = node->component(ComponentType::FULL).lock_ref;
  view.swa_lock_ref = node->component(ComponentType::SWA).lock_ref;
  view.mamba_lock_ref = node->component(ComponentType::MAMBA).lock_ref;
  view.swa_uuid = node->component(ComponentType::SWA).uuid;
  view.last_access_time = node->last_access_time;
  view.evictable_leaf = tree_core_->evictable_device_leaves.count(node->id) != 0;
  for (const auto& [_, child] : node->children) {
    view.children.push_back(child->id);
  }
  return view;
}

std::vector<RadixNodeId> UnifiedRadixCache::lru_order(ComponentType component) const {
  if (component == BASE_COMPONENT_TYPE || components_[index_of(component)] == nullptr) {
    return {};
  }
  return tree_core_->lru_list(component).mru_order();
}

// Every allocator here keeps pools of its own, so the allocator evicts and
// gives no answer.
std::optional<bool> evict_to_free_tokens(UnifiedRadixCache* tree_cache,
                                         const UnifiedRadixCache::AllocatorPort& allocator,
                                         std::int64_t num_tokens) {
  allocator.evict_to_free_tokens(tree_cache, num_tokens);
  return std::nullopt;
}

// Disabled prefix sharing owns no victims.
std::optional<bool> evict_from_tree_cache(UnifiedRadixCache* tree_cache, std::int64_t num_tokens) {
  if (tree_cache != nullptr && tree_cache->supports_prefix_sharing()) {
    return evict_to_free_tokens(tree_cache, tree_cache->allocator_port(), num_tokens);
  }
  return std::nullopt;
}

}  // namespace qvac_grid
