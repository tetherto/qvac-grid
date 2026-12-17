// The L3 -> L2 storage prefetch lifecycle of the cache host-memory mode:
// prefetch_from_storage, the timeout wait and deadline vote,
// check_prefetch_progress, handle_prefetch_result,
// check_hybrid_prefetch_result, abandon_attempt / retire_ongoing_prefetch,
// alloc_prefetch_aux_staging, revoke_pending_prefetch and the hit / ack drains
// of the storage control queues.
//
// Not implemented (rejected at startup or with no producer): buffer_only host
// memory (and the storage existence beliefs only it reads), PP prefetch
// tickets, the external cache linker, EAGLE bigram keys, cache_salt, and the
// storage metrics collector (its accounting hooks are no-ops here).
//
// Transfers are values: the scheduler keeps comp_xfers, copies them into the
// operation before it reaches the IO worker, and reads the operation's copy
// back only once the worker has acknowledged its sidecars.

#include <algorithm>
#include <array>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

#include "qvac_grid/mem_cache/hicache_storage.h"
#include "qvac_grid/mem_cache/unified_cache/unified_tree_core.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

namespace qvac_grid {

using unified_cache::BASE_COMPONENT_TYPE;
using unified_cache::CacheAction;
using unified_cache::CacheTransferPhase;
using unified_cache::ComponentTransfers;
using unified_cache::index_of;

namespace {

std::vector<PoolTransfer> flatten(const ComponentTransfers& transfers) {
  std::vector<PoolTransfer> result;
  for (const auto& [ct, values] : transfers) result.insert(result.end(), values.begin(), values.end());
  return result;
}

std::size_t transfer_count(const ComponentTransfers& transfers) {
  std::size_t count = 0;
  for (const auto& [ct, values] : transfers) count += values.size();
  return count;
}

// Copies the operation's (worker-updated) descriptors back over comp_xfers
// and the sidecars that follow them.
void resolve_from_operation(ComponentTransfers& transfers, std::vector<PoolTransfer>& sidecars,
                            const std::vector<PoolTransfer>& pool_transfers) {
  if (pool_transfers.size() != transfer_count(transfers) + sidecars.size())
    throw std::logic_error("HiCache prefetch: operation pool transfers diverged from the plan");
  std::size_t i = 0;
  for (auto& [ct, values] : transfers)
    for (auto& value : values) value = pool_transfers[i++];
  for (auto& value : sidecars) value = pool_transfers[i++];
}

// The operation's pool_transfers: component transfers, then sidecars.
std::vector<PoolTransfer> operation_transfers(const ComponentTransfers& transfers,
                                              const std::vector<PoolTransfer>& sidecars) {
  auto result = flatten(transfers);
  result.insert(result.end(), sidecars.begin(), sidecars.end());
  return result;
}

HostIndices slice(const HostIndices& indices, std::size_t begin, std::size_t end) {
  if (!indices) return nullptr;
  end = std::min(end, indices->size());
  begin = std::min(begin, end);
  return std::make_shared<const std::vector<std::int64_t>>(indices->begin() + static_cast<std::ptrdiff_t>(begin),
                                                           indices->begin() + static_cast<std::ptrdiff_t>(end));
}

CacheRequestHandle handle_of(const PrefetchOperation& operation) {
  return CacheRequestHandle{operation.request_id, operation.attempt_id};
}

// zlib.crc32 (IEEE 802.3), for the live-prefetch digest.
std::uint32_t crc32(std::string_view data) {
  std::uint32_t crc = 0xFFFFFFFFu;
  for (const unsigned char byte : data) {
    crc ^= byte;
    for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
  }
  return ~crc;
}

}  // namespace

UnifiedRadixCache::OngoingPrefetch* UnifiedRadixCache::find_prefetch(const CacheRequestHandle& request) {
  const auto it = ongoing_prefetch_index_.find(request);
  return it == ongoing_prefetch_index_.end() ? nullptr : &it->second->second;
}

UnifiedRadixCache::OngoingPrefetch UnifiedRadixCache::take_prefetch(const CacheRequestHandle& request) {
  const auto it = ongoing_prefetch_index_.find(request);
  if (it == ongoing_prefetch_index_.end())
    throw std::logic_error("HiCache prefetch: no ongoing prefetch for request " + request.rid);
  OngoingPrefetch info = std::move(it->second->second);
  ongoing_prefetch_.erase(it->second);
  ongoing_prefetch_index_.erase(it);
  return info;
}

bool UnifiedRadixCache::is_backuped(RadixNodeId node) const {
  return tree_core_->node_by_id(node)->backuped();
}

std::optional<std::string> UnifiedRadixCache::get_last_hash_value(RadixNodeId node) const {
  return tree_core_->get_last_hash_value(node);
}

std::vector<std::string> UnifiedRadixCache::get_prefix_hash_values(RadixNodeId node) const {
  return tree_core_->get_prefix_hash_values(node);
}

// page_size / 1024 * the storage runtime config's per-Ki-token budget.
double UnifiedRadixCache::prefetch_timeout_per_page() const {
  return static_cast<double>(page_size_) / 1024.0 * storage_runtime_config_.prefetch_timeout_per_ki_token;
}

// prefetch_from_storage (cache mode, no PP ticket).
std::optional<bool> UnifiedRadixCache::prefetch_from_storage(const CacheRequestHandle& request,
    RadixNodeId last_host_node_id, std::vector<std::int64_t> new_input_tokens,
    std::optional<std::string> last_hash, std::optional<std::vector<std::string>> prefix_keys,
    std::int64_t matched_prefix_len, std::optional<std::string> extra_key,
    std::optional<std::int64_t> storage_hit_end) {
  if (!enable_storage_ || !cache_controller_) return std::nullopt;
  storage_prefetch_retries_.cancel(request.rid);
  if (const auto wait = storage_prefetch_wait_.find(request);
      wait != storage_prefetch_wait_.end() && wait->second.expired)
    return std::nullopt;
  if (find_prefetch(request)) return std::nullopt;
  // Prefix-covered writes justify extending a known hit to the left, never
  // beyond its confirmed right endpoint. No bigram keys: no boundary token.
  const std::int64_t storage_start = matched_prefix_len;
  const auto requested = static_cast<std::int64_t>(new_input_tokens.size());
  bool assume_stored = storage_hit_end && storage_start < *storage_hit_end &&
                       *storage_hit_end <= storage_start + requested;
  if (assume_stored) new_input_tokens.resize(static_cast<std::size_t>(*storage_hit_end - storage_start));
  // Key the span by the request's namespace, never the anchor's.
  const auto anchor_extra_key = tree_core_->prefetch_anchor_extra_key(last_host_node_id);
  if (anchor_extra_key && anchor_extra_key != extra_key)
    throw std::logic_error("prefetch anchor namespace differs from the request namespace");
  new_input_tokens.resize(new_input_tokens.size() -
                          new_input_tokens.size() % static_cast<std::size_t>(page_size_));
  const auto prefetch_length = static_cast<std::int64_t>(new_input_tokens.size());
  assume_stored = assume_stored && storage_start + prefetch_length == *storage_hit_end;
  // No lookup is issued below the threshold, so no retry is armed.
  if (prefetch_length < storage_runtime_config_.prefetch_threshold) return std::nullopt;
  auto& cc = controller_storage();
  if (cc.prefetch_rate_limited()) {
    // Paced: the limiter clears as transfers finish.
    storage_prefetch_retries_.poll_miss(request.rid, storage_hit_end);
    return std::nullopt;
  }

  auto anchor_lock_params = tree_core_->inc_host_lock_ref(last_host_node_id).to_dec_params();
  ComponentTransfers comp_xfers;
  for (const auto ct : tree_components_) {
    if (ct == BASE_COMPONENT_TYPE) continue;
    // Sized now, allocated at hit time next to the KV staging.
    const auto prep = components_[index_of(ct)]->prepare_prefetch(last_host_node_id, prefetch_length);
    if (prep.staging_tokens == 0) continue;
    auto transfers = tree_core_->build_hicache_transfers(
        ct, last_host_node_id, CacheTransferPhase::PREFETCH,
        unified_cache::PrefetchTransferArgs{prefetch_length, prep.staging_tokens});
    if (!transfers.empty()) comp_xfers.emplace(ct, std::move(transfers));
  }
  PoolTransfer kv;
  kv.name = "kv";
  auto sidecars = build_sidecar_transfers(CacheTransferPhase::PREFETCH, kv, comp_xfers);
  const auto aux = operation_transfers(comp_xfers, sidecars);
  auto operation = cc.prefetch(request.rid, new_input_tokens, extra_key, std::move(last_hash),
                               std::move(prefix_keys),
                               aux.empty() ? std::nullopt : std::optional<std::vector<PoolTransfer>>(aux),
                               assume_stored, request.attempt_id);
  // The requested span stays stable for the wait budget.
  operation->stats_requested_tokens = prefetch_length;
  operation->storage_start = storage_start;
  ongoing_prefetch_.emplace_back(
      request, OngoingPrefetch{last_host_node_id, std::move(new_input_tokens), std::move(extra_key), nullptr,
                               operation, std::move(anchor_lock_params), std::move(comp_xfers),
                               std::move(sidecars)});
  ongoing_prefetch_index_.emplace(request, std::prev(ongoing_prefetch_.end()));
  // Cache mode reserves the requested span up front.
  cc.prefetch_tokens_occupied += prefetch_length;
  return std::nullopt;
}

// The budget starts at the first blocked admission poll; refetches keep it.
void UnifiedRadixCache::start_storage_prefetch_wait(const PrefetchOperation& operation) {
  if (storage_runtime_config_.prefetch_stop_policy != "timeout") return;
  const auto request = handle_of(operation);
  if (storage_prefetch_wait_.contains(request)) return;
  const auto pages = operation.stats_requested_tokens / page_size_;
  StoragePrefetchWait wait;
  wait.timeout_s = storage_runtime_config_.prefetch_timeout_base +
                   static_cast<double>(pages) * prefetch_timeout_per_page();
  wait.started = std::chrono::steady_clock::now();
  storage_prefetch_wait_.emplace(request, wait);
}

bool UnifiedRadixCache::prefetch_deadline_expired(const PrefetchOperation& operation) const {
  // KV landed: cutting the pending sidecar read would salvage nothing.
  if (operation.host_indices &&
      operation.completed_tokens.load() >= static_cast<std::int64_t>(operation.hash_value.size()) * page_size_)
    return false;
  const auto wait = storage_prefetch_wait_.find(handle_of(operation));
  if (wait == storage_prefetch_wait_.end()) return false;
  if (wait->second.expired) return true;
  return wait->second.started &&
         std::chrono::duration<double>(std::chrono::steady_clock::now() - *wait->second.started).count() >
             wait->second.timeout_s;
}

void UnifiedRadixCache::mark_prefetch_deadline_expired(PrefetchOperation& operation) {
  operation.deadline_expired = true;
  storage_prefetch_retries_.cancel(operation.request_id);
  storage_prefetch_wait_[handle_of(operation)].expired = true;
}

bool UnifiedRadixCache::can_terminate_prefetch(const PrefetchOperation& operation) const {
  const auto& policy = storage_runtime_config_.prefetch_stop_policy;
  if (policy == "best_effort") return true;
  // Completion is committed by the ACK drain.
  if (policy == "wait_complete") return false;
  if (policy == "timeout") {
    // The verdict is agreed once per tick by vote_prefetch_deadlines.
    const auto wait = storage_prefetch_wait_.find(handle_of(operation));
    return wait != storage_prefetch_wait_.end() && wait->second.expired;
  }
  return true;
}

// One MAX vote per tick over every live prefetch (MIN of the negated
// verdicts); PP0 decides.
void UnifiedRadixCache::vote_prefetch_deadlines() {
  if (storage_runtime_config_.prefetch_stop_policy != "timeout" || ongoing_prefetch_.empty()) return;
  std::vector<std::int64_t> verdicts;
  verdicts.reserve(ongoing_prefetch_.size());
  for (const auto& [request, info] : ongoing_prefetch_)
    verdicts.push_back(hicache_sync_.pp_rank == 0 && prefetch_deadline_expired(*info.operation) ? -1 : 0);
  all_reduce_hicache(verdicts);
  std::size_t i = 0;
  for (auto& [request, info] : ongoing_prefetch_) {
    if (verdicts[i++] != 0) {
      mark_prefetch_deadline_expired(*info.operation);
      controller_storage().terminate_prefetch(*info.operation);
    }
  }
}

// The write_back reclaim digest and, while the deadline vote reads it, the
// live prefetch set in insertion order.
std::uint64_t UnifiedRadixCache::hicache_sync_digest() const {
  std::uint64_t digest = tree_core_->write_back_duplicate_reclaim_digest;
  if (enable_storage_ && storage_runtime_config_.prefetch_stop_policy == "timeout" &&
      !ongoing_prefetch_.empty()) {
    std::string live;
    bool first = true;
    for (const auto& [request, info] : ongoing_prefetch_) {
      if (!first) live.push_back('\0');
      first = false;
      live += request.rid;
      live.push_back('\0');
      live += std::to_string(request.attempt_id);
    }
    digest = digest * 1000003u + crc32(live) + 1u;
  }
  // [digest, -digest] travel as int64: keep it below 2^62.
  return digest & ((std::uint64_t{1} << 62) - 1);
}

// check_prefetch_progress.
bool UnifiedRadixCache::check_prefetch_progress(const CacheRequestHandle& request) {
  auto* info = find_prefetch(request);
  if (!info) return true;
  const auto operation = info->operation;
  if (!operation->is_terminated()) {
    if (!can_terminate_prefetch(*operation)) {
      start_storage_prefetch_wait(*operation);
      return false;
    }
    if (storage_runtime_config_.prefetch_stop_policy == "timeout") mark_prefetch_deadline_expired(*operation);
  }
  controller_storage().terminate_prefetch(*operation);
  if (!operation->host_indices) {
    if (!operation->deadline_expired) storage_prefetch_retries_.poll_miss(request.rid);
    revoke_pending_prefetch(request);
  } else {
    handle_prefetch_result(operation);
  }
  return true;
}

// Owns host_indices[0:completed_tokens] and, once acknowledged, the sidecar
// hits; inserts them or releases them.
void UnifiedRadixCache::handle_prefetch_result(const std::shared_ptr<PrefetchOperation>& operation) {
  const auto request = handle_of(*operation);
  auto* info = find_prefetch(request);
  if (!info) throw std::logic_error("HiCache prefetch result for an untracked request " + request.rid);
  if (!info->host_indices) throw std::logic_error("HiCache prefetch result without host staging");
  if (!check_hybrid_prefetch_result(request, *operation, info->host_indices)) return;
  const TotalsInvalidator invalidate(*this);
  auto& cc = controller_storage();
  const auto completed_tokens = static_cast<std::size_t>(operation->completed_tokens.load());
  const auto host_indices = slice(info->host_indices, 0, completed_tokens);
  const std::span<const std::int64_t> fetched_key(info->prefetch_key.data(), completed_tokens);
  const std::span<const std::string> hash_value(operation->hash_value.data(),
                                                completed_tokens / static_cast<std::size_t>(page_size_));
  auto insert_result = tree_core_->insert_host(info->anchor_node_id, fetched_key, info->extra_key.has_value(),
                                               info->extra_key.value_or(std::string{}), *host_indices, hash_value);
  // The host-insert walk's actions come before the transfer commit.
  apply_cache_actions(insert_result.cache_actions);
  std::int64_t loaded_from_storage = 0;
  if (insert_result.host_insert_dropped) {
    const auto extra = flatten(info->comp_xfers);
    cc.append_host_mem_release(host_indices, extra);
  } else {
    if (operation->pool_transfers && operation->pool_transfers_done)
      resolve_from_operation(info->comp_xfers, info->sidecar_xfers, *operation->pool_transfers);
    std::vector<CacheAction> commit_actions;
    tree_core_->commit_hicache_transfers(
        info->anchor_node_id, CacheTransferPhase::PREFETCH, info->comp_xfers, commit_actions,
        unified_cache::PrefetchCommitArgs{&insert_result, &operation->pool_storage_result});
    apply_cache_actions(commit_actions);
    if (insert_result.prefix_len > 0)
      host_pool_group_->free(slice(host_indices, 0, static_cast<std::size_t>(insert_result.prefix_len)));
    loaded_from_storage = static_cast<std::int64_t>(completed_tokens) - insert_result.prefix_len;
  }
  tree_core_->dec_host_lock_ref(info->anchor_node_id, info->anchor_lock_params);
  const auto requested = static_cast<std::int64_t>(info->prefetch_key.size());
  take_prefetch(request);
  cc.prefetch_tokens_occupied -= requested;
  prefetch_loaded_tokens_by_reqid_[request] = loaded_from_storage;
  if (loaded_from_storage > 0)
    prefetch_loaded_storage_start_by_reqid_[request] = operation->storage_start + insert_result.prefix_len;
  else
    prefetch_loaded_storage_start_by_reqid_.erase(request);
}

// SWA / Mamba state is all-or-nothing; any pool shortfall discards the whole
// prefetch. Beliefs are not healed: cache mode keeps no storage existence
// beliefs.
bool UnifiedRadixCache::check_hybrid_prefetch_result(const CacheRequestHandle& request,
                                                     PrefetchOperation& operation,
                                                     const HostIndices& host_indices) {
  auto* info = find_prefetch(request);
  if (!info || transfer_count(info->comp_xfers) == 0) return true;
  const auto completed_tokens = operation.completed_tokens.load();
  const auto expected_tokens = static_cast<std::int64_t>(operation.hash_value.size()) * page_size_;
  // Until the sidecar acknowledgement the IO worker still owns the
  // operation's transfers, and no pool has reported a hit.
  bool all_succeeded = operation.pool_transfers_done && completed_tokens == expected_tokens;
  if (all_succeeded && operation.pool_transfers) {
    const auto& hits = operation.pool_storage_result.extra_pool_hit_pages;
    for (const auto& transfer : *operation.pool_transfers) {
      if (transfer.indices_from_pool == std::optional<std::string>("kv")) continue;
      const auto hit = hits.find(transfer.name);
      const std::int64_t count = hit == hits.end() ? 0 : hit->second;
      if (!transfer.keys || count != static_cast<std::int64_t>(transfer.keys->size())) {
        all_succeeded = false;
        break;
      }
    }
  }
  if (all_succeeded) return true;
  std::cerr << "HiCache hybrid prefetch discarded req=" << request.rid << " reason="
            << (operation.deadline_expired ? "deadline" : "storage_transfer") << " completed="
            << completed_tokens << " requested=" << expected_tokens << '\n';
  // The prefetch IO acknowledgement releases the untransferred tail.
  std::vector<PoolTransfer> extra;
  if (operation.pool_transfers_done && operation.pool_transfers) extra = *operation.pool_transfers;
  retire_ongoing_prefetch(request, slice(host_indices, 0, static_cast<std::size_t>(completed_tokens)),
                          operation.pool_transfers_done ? &extra : nullptr);
  prefetch_loaded_tokens_by_reqid_[request] = 0;
  prefetch_loaded_storage_start_by_reqid_.erase(request);
  return false;
}

// pop_prefetch_loaded_span.
std::pair<std::int64_t, std::optional<std::int64_t>> UnifiedRadixCache::pop_prefetch_loaded_span(
    const CacheRequestHandle& request) {
  std::pair<std::int64_t, std::optional<std::int64_t>> span{0, std::nullopt};
  if (const auto it = prefetch_loaded_tokens_by_reqid_.find(request); it != prefetch_loaded_tokens_by_reqid_.end()) {
    span.first = it->second;
    prefetch_loaded_tokens_by_reqid_.erase(it);
  }
  if (const auto it = prefetch_loaded_storage_start_by_reqid_.find(request);
      it != prefetch_loaded_storage_start_by_reqid_.end()) {
    span.second = it->second;
    prefetch_loaded_storage_start_by_reqid_.erase(it);
  }
  return span;
}

// Cache mode; storage metrics are not implemented.
void UnifiedRadixCache::finish_storage_prefetch_admission(const CacheRequestHandle& request) {
  storage_prefetch_wait_.erase(request);
}

void UnifiedRadixCache::abandon_attempt(const CacheRequestHandle& request) {
  storage_prefetch_wait_.erase(request);
  prefetch_loaded_tokens_by_reqid_.erase(request);
  prefetch_loaded_storage_start_by_reqid_.erase(request);
  storage_prefetch_retries_.cancel(request.rid);
  auto* info = find_prefetch(request);
  if (!info) return;
  auto& cc = controller_storage();
  const auto operation = info->operation;
  if (!operation->host_indices) {
    cc.terminate_prefetch(*operation);
    revoke_pending_prefetch(request);
    return;
  }
  const auto completed_tokens = cc.terminate_prefetch(*operation).first;
  std::vector<PoolTransfer> extra;
  if (operation->pool_transfers_done && operation->pool_transfers) extra = *operation->pool_transfers;
  retire_ongoing_prefetch(request, slice(info->host_indices, 0, static_cast<std::size_t>(completed_tokens)),
                          operation->pool_transfers_done ? &extra : nullptr);
}

void UnifiedRadixCache::retire_ongoing_prefetch(const CacheRequestHandle& request, HostIndices host_indices,
                                                const std::vector<PoolTransfer>* extra_pools) {
  auto info = take_prefetch(request);
  tree_core_->dec_host_lock_ref(info.anchor_node_id, info.anchor_lock_params);
  auto& cc = controller_storage();
  cc.append_host_mem_release(std::move(host_indices),
                             extra_pools ? std::span<const PoolTransfer>(*extra_pools)
                                         : std::span<const PoolTransfer>{});
  cc.prefetch_tokens_occupied =
      std::max<std::int64_t>(0, cc.prefetch_tokens_occupied - static_cast<std::int64_t>(info.prefetch_key.size()));
}

// revoke_pending_prefetch: retired before any IO transfer.
void UnifiedRadixCache::revoke_pending_prefetch(const CacheRequestHandle& request) {
  auto* info = find_prefetch(request);
  if (!info) return;
  const auto extra = flatten(info->comp_xfers);
  retire_ongoing_prefetch(request, nullptr, &extra);
}

// Every pool's staging or none.
bool UnifiedRadixCache::alloc_prefetch_aux_staging(OngoingPrefetch& info, std::int64_t hit_tokens) {
  const auto hit_pages = hit_tokens / page_size_;
  std::vector<PoolTransfer*> taken;
  for (auto& [ct, transfers] : info.comp_xfers) {
    for (auto& transfer : transfers) {
      if (transfer.host_indices || transfer.indices_from_pool) continue;
      std::int64_t pool_page_size = page_size_;
      for (const auto& entry : host_pool_group_->entries())
        if (entry.name == transfer.name) pool_page_size = entry.host_pool->logical_page_size();
      const auto keys = transfer.keys ? static_cast<std::int64_t>(transfer.keys->size()) : 0;
      const auto num_tokens = std::min(keys, hit_pages) * pool_page_size;
      if (num_tokens == 0) continue;
      auto host_indices = components_[index_of(ct)]->alloc_prefetch_staging(num_tokens);
      if (!host_indices) {
        std::vector<PoolTransfer> release;
        for (auto* t : taken) release.push_back(*t);
        controller_storage().append_host_mem_release(nullptr, release);
        for (auto* t : taken) t->host_indices.reset();
        return false;
      }
      transfer.host_indices = std::move(host_indices);
      taken.push_back(&transfer);
    }
  }
  return true;
}

// Cache mode: allocate the hit-sized host staging and launch the transfer; any
// shortfall revokes and re-arms a retry.
void UnifiedRadixCache::try_alloc_storage_hit(const std::shared_ptr<PrefetchOperation>& operation) {
  const auto request = handle_of(*operation);
  auto* info = find_prefetch(request);
  if (!info) return;  // aborted / cleaned
  if (operation->is_terminated()) {
    revoke_pending_prefetch(request);
    return;
  }
  auto& cc = controller_storage();
  const auto hit_tokens = operation->storage_hit_count;
  // Hybrid pools are trailing-window aligned: only full-only models may
  // truncate the prefix to fit host capacity.
  const bool allow_partial = info->comp_xfers.empty();
  auto [host_indices, alloc_len] = cc.allocate_storage_hit(
      *operation, hit_tokens, allow_partial,
      allow_partial ? storage_runtime_config_.prefetch_threshold : hit_tokens,
      [this](std::int64_t num_tokens) { return evict_host(num_tokens); });
  const auto retry_end = operation->storage_start + operation->storage_hit_count;
  if (!host_indices) {
    revoke_pending_prefetch(request);
    storage_prefetch_retries_.poll_miss(request.rid, retry_end);
    return;
  }
  // The hit allocation re-keyed the operation's trailing pools.
  if (operation->pool_transfers)
    resolve_from_operation(info->comp_xfers, info->sidecar_xfers, *operation->pool_transfers);
  if (!alloc_prefetch_aux_staging(*info, hit_tokens)) {
    cc.append_host_mem_release(host_indices);
    revoke_pending_prefetch(request);
    storage_prefetch_retries_.poll_miss(request.rid, retry_end);
    return;
  }
  if (operation->pool_transfers)
    *operation->pool_transfers = operation_transfers(info->comp_xfers, info->sidecar_xfers);
  operation->storage_hit_count = alloc_len;
  operation->hash_value.resize(static_cast<std::size_t>(alloc_len / page_size_));
  operation->host_indices = host_indices;
  info->host_indices = std::move(host_indices);
  cc.prefetch_buffer().put(operation);
}

void UnifiedRadixCache::drain_and_alloc_storage_hit(std::int64_t n_storage_hit) {
  auto& cc = controller_storage();
  for (std::int64_t i = 0; i < n_storage_hit; ++i) {
    std::shared_ptr<PrefetchOperation> operation;
    while (!operation)
      if (auto item = cc.prefetch_hit_queue().get(std::chrono::milliseconds(1000))) operation = *item;
    const auto request = handle_of(*operation);
    if (!find_prefetch(request)) continue;
    if (operation->is_terminated()) {
      // A storage miss can retry; a policy deadline cannot.
      if (!operation->deadline_expired) storage_prefetch_retries_.poll_miss(request.rid);
      revoke_pending_prefetch(request);
      continue;
    }
    if (operation->storage_hit_count < storage_runtime_config_.prefetch_threshold) {
      // Below-threshold hits are not worth the transfer.
      storage_prefetch_retries_.poll_miss(request.rid);
      revoke_pending_prefetch(request);
      continue;
    }
    try_alloc_storage_hit(operation);
  }
}

void UnifiedRadixCache::drain_ack_prefetch(std::int64_t n_ack_prefetch) {
  auto& cc = controller_storage();
  for (std::int64_t i = 0; i < n_ack_prefetch; ++i) {
    std::shared_ptr<PrefetchAck> ack;
    while (!ack)
      if (auto item = cc.ack_prefetch_queue().get(std::chrono::milliseconds(1000))) ack = *item;
    const auto& operation = ack->operation;
    const auto* info = find_prefetch(handle_of(*operation));
    const bool is_current = info && info->operation == operation;
    if (ack->completed_tokens && is_current) {
      if (operation->completed_tokens.load() > *ack->completed_tokens)
        throw std::logic_error("HiCache prefetch acknowledgement moved completion backwards");
      operation->completed_tokens = *ack->completed_tokens;
    }
    if (ack->pool_hits && is_current) {
      operation->pool_storage_result.update_extra_pool_hit_pages(*ack->pool_hits);
      operation->pool_transfers_done = true;
    }
    if (ack->completed_req.value_or(false)) {
      // check_prefetch_progress has not run for this request yet.
      if (is_current) handle_prefetch_result(operation);
      if (operation->ack_releases_incomplete_host_indices && operation->host_indices) {
        std::vector<PoolTransfer> extra;
        if (!operation->pool_transfers_done && operation->pool_transfers) extra = *operation->pool_transfers;
        cc.append_host_mem_release(
            slice(operation->host_indices, static_cast<std::size_t>(operation->completed_tokens.load()),
                  operation->host_indices->size()),
            extra);
      }
    }
  }
}

}  // namespace qvac_grid
