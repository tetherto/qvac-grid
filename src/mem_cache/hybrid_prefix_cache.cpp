#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"

#include "qvac_grid/mem_cache/token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

// A decoding request frees its out-of-window SWA slots once this many tokens
// have slid out. cache_unfinished also frees out-of-window slots before
// inserting; there is no early window release.
constexpr std::int64_t kSwaEvictionInterval = 128;

std::int64_t ceil_to_page(std::int64_t length, std::int64_t page_size) {
  return (length + page_size - 1) / page_size * page_size;
}

}  // namespace

HybridPrefixCache::HybridPrefixCache(HybridPrefixCacheConfig config, HybridStateOps state_ops)
    : config_(config), state_ops_(std::move(state_ops)) {
  if (config_.page_size < 1) throw std::invalid_argument("hybrid prefix cache page_size < 1");
  if (config_.hybrid_cache_checkpoints_level != 2 && config_.hybrid_cache_checkpoints_level != 3)
    throw std::invalid_argument("--hybrid-cache-checkpoints-level must be 2 or 3");
  if (config_.mamba_slots < 0)
    throw std::invalid_argument("hybrid prefix cache: Mamba slot capacity must be nonnegative");
  const bool hybrid_swa = config_.sliding_window_size.has_value();
  const bool hybrid_ssm = config_.mamba_slots > 0;
  if (hybrid_ssm && config_.enable_radix &&
      !config_.enable_mamba_extra_buffer && config_.page_size != 1)
    throw std::invalid_argument("no_buffer requires page_size=1");
  if (hybrid_ssm && !config_.enable_mamba_extra_buffer && config_.enable_overlap)
    throw std::invalid_argument("no_buffer requires non-overlap scheduling");
  if (config_.mamba_track_slots != 1 && config_.mamba_track_slots != 2)
    throw std::invalid_argument("hybrid prefix cache: one or two Mamba tracking slots");
  if (config_.kv_slots <= 0)
    throw std::invalid_argument("hybrid prefix cache needs KV slots");
  if (hybrid_swa && hybrid_ssm)
    throw std::invalid_argument(
        "hybrid prefix cache: FULL + SWA + MAMBA is not supported yet");
  if (hybrid_swa) {
    if (*config_.sliding_window_size <= 0 || config_.swa_kv_slots <= 0)
      throw std::invalid_argument(
          "hybrid prefix cache: a sliding-window model needs a positive window and SWA KV "
          "slots");
    // Both enabled and disabled caching use UnifiedRadixCache.
    swa_.emplace(config_.kv_slots, config_.swa_kv_slots, config_.page_size,
                 /*need_sort=*/false);
  } else if (config_.page_size > 1) {
    paged_.emplace(config_.kv_slots, config_.page_size, /*need_sort=*/false);
  }
  (void)reset();
  if (hybrid_swa) {
    // A hybrid sliding-window model's tree is FULL + SWA over the
    // SWATokenToKVPoolAllocator.
    CacheInitParams params;
    params.disable = !config_.enable_radix;
    params.page_size = config_.page_size;
    params.tree_components = {unified_cache::ComponentType::FULL,
                              unified_cache::ComponentType::SWA};
    params.sliding_window_size = config_.sliding_window_size;
    tree_.emplace(UnifiedRadixCache::swa_allocator_port(*swa_), params);
  } else {
    // One KV pool (no SWA side) and the recurrent-state allocator.
    UnifiedRadixCache::AllocatorPort allocator;
    allocator.free_kv = [this](const std::vector<std::int32_t>& slots) {
      if (paged_) {
        // FreeDeviceKV: tree values are page-exact row segments.
        const std::vector<std::int64_t> indices(slots.begin(), slots.end());
        paged_->free_segment(indices, 0);
      } else {
        free_kv_.insert(free_kv_.end(), slots.begin(), slots.end());
      }
    };
    allocator.free_mamba = [this](std::int32_t slot) { release_mamba_slot(slot); };
    allocator.take_mamba = [this] { return try_alloc_mamba(); };
    // Pages a free group still holds are not available (paged allocator).
    allocator.available_size = [this] { return available_kv(); };
    // The free slots of the static pool; the admission group's pre-taken
    // slots are not among them.
    allocator.mamba_available_size = [this] { return available_mamba(); };
    // A hybrid SSM model's tree is FULL + MAMBA.
    CacheInitParams params;
    params.disable = !config_.enable_radix;
    params.page_size = config_.page_size;
    params.tree_components = {unified_cache::ComponentType::FULL};
    if (hybrid_ssm) params.tree_components.push_back(unified_cache::ComponentType::MAMBA);
    params.mamba_cache_chunk_size = config_.checkpoint_grid;
    params.mamba_max_states_per_path = config_.hybrid_cache_checkpoints_level < 3 ? 1 : -1;
    tree_.emplace(std::move(allocator), params);
  }
}

bool HybridPrefixCache::reset() {
  if (tree_ && !tree_->reset()) return false;
  // Allocator clear(): the free lists restart at 1..size.
  free_kv_.clear();
  free_mamba_.clear();
  if (swa_) {
    swa_->clear();
  } else if (paged_) {
    paged_->clear();
  } else {
    for (std::int64_t slot = 1; slot <= config_.kv_slots; ++slot)
      free_kv_.push_back(static_cast<std::int32_t>(slot));
  }
  for (std::int64_t slot = 1; slot <= config_.mamba_slots; ++slot)
    free_mamba_.push_back(static_cast<std::int32_t>(slot));
  return true;
}

std::int64_t HybridPrefixCache::evictable_kv() const {
  return tree_ ? tree_->full_evictable_size() : 0;
}

std::int64_t HybridPrefixCache::evictable_mamba() const {
  return tree_ ? tree_->mamba_evictable_size() : 0;
}

std::int64_t HybridPrefixCache::evictable_swa() const {
  return tree_ ? tree_->swa_evictable_size() : 0;
}

void HybridPrefixCache::evict_from_tree_cache(std::int64_t num_tokens) {
  // The allocator's evict_to_free_tokens (its SWA arm when the port is bound
  // to the SWA allocator). Callers ignore the answer.
  (void)qvac_grid::evict_from_tree_cache(tree_ ? &*tree_ : nullptr, num_tokens);
}

bool HybridPrefixCache::check_decode_capacity(std::int64_t num_tokens) {
  // The allocator's evict_to_free_tokens, then its available_size().
  if (tree_) tree_->allocator_port().evict_to_free_tokens(&*tree_, num_tokens);
  const std::int64_t available = swa_ ? swa_->available_size() : available_kv();
  return available >= num_tokens;
}

std::vector<std::int32_t> HybridPrefixCache::alloc_paged_extend(
    const std::vector<HybridCacheRequest*>& rows, const std::vector<std::int64_t>& prefix_lens,
    const std::vector<std::int64_t>& seq_lens, const char* what) {
  // Over-estimate one new page per row.
  std::int64_t total = 0;
  std::vector<std::int64_t> last_loc;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    total += seq_lens[i] - prefix_lens[i];
    last_loc.push_back(prefix_lens[i] > 0
                           ? rows[i]->kv[static_cast<std::size_t>(prefix_lens[i] - 1)]
                           : -1);
  }
  evict_from_tree_cache(total + static_cast<std::int64_t>(rows.size()) * config_.page_size);
  const auto out = swa_ ? swa_->alloc_extend(prefix_lens, seq_lens, last_loc, total)
                        : paged_->alloc_extend(prefix_lens, seq_lens, last_loc, total);
  if (!out)
    throw std::runtime_error(std::string(what) + " out of memory: need " + std::to_string(total) +
                             " tokens, have " +
                             std::to_string(swa_ ? swa_->available_size()
                                                 : paged_->available_size()));
  return std::vector<std::int32_t>(out->begin(), out->end());
}

void HybridPrefixCache::free_kv_row(
    const HybridCacheRequest& request,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& ranges) {
  for (const auto& [start, end] : ranges) {
    if (end <= start) continue;
    const std::vector<std::int64_t> indices(request.kv.begin() + start, request.kv.begin() + end);
    paged_->free_segment(indices, start);
  }
}

void HybridPrefixCache::free_group_begin() {
  if (paged_) {
    paged_->free_group_begin();
  } else if (swa_) [[unlikely]] {
    swa_->free_group_begin();
  }
}

void HybridPrefixCache::free_group_end() {
  if (paged_) {
    paged_->free_group_end();
  } else if (swa_) [[unlikely]] {
    swa_->free_group_end();
  }
}

std::vector<std::int32_t> HybridPrefixCache::alloc_kv(std::int64_t count) {
  evict_from_tree_cache(count);
  if (static_cast<std::int64_t>(free_kv_.size()) < count)
    throw std::runtime_error("KV pool exhausted: need " + std::to_string(count) + ", have " +
                             std::to_string(free_kv_.size()));
  std::vector<std::int32_t> slots(free_kv_.begin(), free_kv_.begin() + count);
  free_kv_.erase(free_kv_.begin(), free_kv_.begin() + count);
  return slots;
}

std::vector<std::int64_t> HybridPrefixCache::free_kv_list() const {
  if (swa_) {
    const BaseTokenToKVPoolAllocator& full = swa_->full_attn_allocator();
    if (const auto* paged = dynamic_cast<const PagedTokenToKVPoolAllocator*>(&full))
      return {paged->free_pages().begin(), paged->free_pages().end()};
    const auto& token = dynamic_cast<const TokenToKVPoolAllocator&>(full);
    return {token.free_pages().begin(), token.free_pages().end()};
  }
  if (paged_) return {paged_->free_pages().begin(), paged_->free_pages().end()};
  return {free_kv_.begin(), free_kv_.end()};
}

void HybridPrefixCache::mamba_alloc_group_begin(std::int64_t num_reqs) {
  mamba_alloc_group_.reset();
  if (num_reqs <= 0 || num_reqs > static_cast<std::int64_t>(free_mamba_.size())) return;
  mamba_alloc_group_.emplace(free_mamba_.begin(), free_mamba_.begin() + num_reqs);
  free_mamba_.erase(free_mamba_.begin(), free_mamba_.begin() + num_reqs);
}

void HybridPrefixCache::mamba_alloc_group_end() {
  if (mamba_alloc_group_)
    free_mamba_.insert(free_mamba_.end(), mamba_alloc_group_->begin(), mamba_alloc_group_->end());
  mamba_alloc_group_.reset();
}

std::optional<std::int32_t> HybridPrefixCache::try_alloc_mamba() {
  if (mamba_alloc_group_ && !mamba_alloc_group_->empty()) {
    const std::int32_t slot = mamba_alloc_group_->front();
    mamba_alloc_group_->pop_front();
    return slot;
  }
  if (free_mamba_.empty()) return std::nullopt;
  const std::int32_t slot = free_mamba_.front();
  free_mamba_.pop_front();
  return slot;
}

std::optional<std::int32_t> HybridPrefixCache::try_reclaim_mamba() {
  std::optional<std::int32_t> slot = try_alloc_mamba();
  if (!slot && tree_) {
    tree_->evict_for_alloc(KVDemand{.state_slots = 1});
    slot = try_alloc_mamba();
  }
  return slot;
}

std::int32_t HybridPrefixCache::alloc_mamba() {
  const auto slot = try_reclaim_mamba();
  if (!slot) throw std::runtime_error("recurrent state pool exhausted");
  return *slot;
}

void HybridPrefixCache::unlock(HybridCacheRequest& request) {
  if (tree_) tree_->unlock(request.lock);
  request.last_node.reset();
  request.lock.reset();
}

std::int64_t HybridPrefixCache::match(HybridCacheRequest& request,
                                      const std::vector<std::int64_t>& key,
                                      std::int64_t max_prefix_len) {
  request.kv.clear();
  request.kv_committed_len = 0;
  request.cache_protected_len = 0;
  request.branching_seqlen.reset();
  request.swa_branching_seqlen.reset();
  request.last_node.reset();
  request.lock.reset();
  request.cached_tokens = 0;
  request.best_match_node = 0;
  request.host_hit_length = request.mamba_host_hit_length = 0;
  request.window_host_hit_lengths = {};
  if (!supports_prefix_sharing()) return 0;
  // A limit of 0 still matches the root: the request then locks the root and
  // keeps that receipt.
  const std::vector<std::int64_t> prefix(
      key.begin(),
      key.begin() + std::clamp<std::int64_t>(max_prefix_len, 0,
                                             static_cast<std::int64_t>(key.size())));
  UnifiedMatchResult matched = tree_->match_prefix(prefix, request.extra_key);
  request.kv = std::move(matched.device_indices);
  request.cache_protected_len = static_cast<std::int64_t>(request.kv.size());
  request.kv_committed_len = request.cache_protected_len;
  request.cached_tokens = request.cache_protected_len;
  request.last_node = matched.last_node;
  request.best_match_node = matched.best_match_node;
  request.host_hit_length = matched.host_hit_length;
  request.mamba_host_hit_length = matched.mamba_host_hit_length;
  request.window_host_hit_lengths = matched.window_host_hit_lengths;
  request.branching_seqlen = matched.mamba_branching_seqlen;
  request.swa_branching_seqlen = matched.swa_branching_seqlen;
  // An unadmitted request may be matched again after its old source was evicted.
  if (!matched.mamba_value) request.cow_src.reset();
  // Copy-on-write: a fresh working slot seeded from the matched checkpoint.
  // Without a free slot the matched node is locked while one recurrent state
  // is evicted and the slot taken, then released with the lock's receipt.
  if (matched.mamba_value && request.mamba < 0) {
    std::optional<std::int32_t> dst = try_alloc_mamba();
    if (!dst) {
      const IncLockRefResult lock = tree_->inc_lock_ref(matched.last_node);
      tree_->evict_for_alloc(KVDemand{.state_slots = 1});
      dst = try_alloc_mamba();
      tree_->dec_lock_ref(matched.last_node, lock.to_dec_params());
      if (!dst) throw std::runtime_error("Can not alloc mamba cache");
    }
    request.mamba = *dst;
    request.cow_src = *matched.mamba_value;
    request.needs_clear = false;
  }
  return request.cache_protected_len;
}

std::optional<std::int64_t> HybridPrefixCache::init_load_back(HybridCacheRequest& request) {
  if (!tree_ || !request.last_node)
    throw std::logic_error("HiCache admission requires a matched request");
  const auto previous = *request.last_node;
  const auto loaded = tree_->init_load_back({.best_match_node = request.best_match_node,
      .host_hit_length = request.host_hit_length, .req = &request});
  if (!loaded) return {};
  const auto [count, anchor] = *loaded;
  if (count > 0) {
    auto indices = tree_->collect_full_device_indices(anchor, previous);
    if (static_cast<std::int64_t>(indices.size()) != count)
      throw std::logic_error("HiCache restored FULL row length changed during admission");
    request.kv.insert(request.kv.end(), indices.begin(), indices.end());
    request.cache_protected_len = static_cast<std::int64_t>(request.kv.size());
    request.kv_committed_len = request.cache_protected_len;
    request.cached_tokens = request.cache_protected_len;
  }
  request.last_node = anchor;
  return count;
}

void HybridPrefixCache::not_admitted(HybridCacheRequest& request) {
  if (request.cow_src && request.mamba >= 0) {
    free_mamba_.push_back(request.mamba);
    request.mamba = -1;
  }
  request.cow_src.reset();
  request.kv.clear();
  request.kv_committed_len = 0;
  request.cache_protected_len = 0;
  // Admission locks the matched node (admit); a request released before it
  // ran gives that lock back here.
  if (request.lock && tree_) tree_->unlock(request.lock);
  request.last_node.reset();
  request.lock.reset();
}

void HybridPrefixCache::admit(HybridCacheRequest& request) {
  // Persist the release receipt.
  if (request.last_node && tree_)
    request.lock = tree_->lock(*request.last_node);
}

DecLockRefParams HybridPrefixCache::lock_matched(const HybridCacheRequest& request) {
  // inc_lock_ref; unlock_matched replays the receipt.
  if (!request.last_node || !tree_) return {};
  return tree_->inc_lock_ref(*request.last_node).to_dec_params();
}

void HybridPrefixCache::unlock_matched(const HybridCacheRequest& request,
                                       const DecLockRefParams& receipt) {
  if (request.last_node && tree_) tree_->dec_lock_ref(*request.last_node, receipt, false);
}

HybridExtendPlan HybridPrefixCache::prepare_extend(const std::vector<HybridExtendRow>& rows) {
  if (swa_) [[unlikely]] return prepare_extend_swa(rows);
  // Count only slots acquire will hand out. Prefix matches can already own a
  // COW working slot, and continuing chunks already own both their working
  // slot and track pair.
  std::int64_t needed = 0;
  for (const auto& row : rows) {
    if (config_.mamba_slots > 0 && row.request->mamba < 0) ++needed;
    if (tracks_checkpoints() && row.request->ping_pong[0] < 0) needed += config_.mamba_track_slots;
  }
  const std::int64_t available = available_mamba();
  if (available < needed && tree_)
    tree_->evict_for_alloc(KVDemand{.state_slots = needed});
  // The working slots of every request holding none, in one take, then each
  // request's tracking slots. They are the mamba extra buffer, allocated only
  // with the radix cache (enable_mamba_extra_buffer requires it); without it a
  // request holds one recurrent slot and nothing is tracked.
  for (const auto& row : rows) {
    auto& request = *row.request;
    if (config_.mamba_slots > 0 && request.mamba < 0) {
      request.mamba = alloc_mamba();
      request.needs_clear = true;
    }
  }
  for (const auto& row : rows) {
    auto& request = *row.request;
    if (tracks_checkpoints() && request.ping_pong[0] < 0) {
      for (std::int64_t slot = 0; slot < config_.mamba_track_slots; ++slot)
        request.ping_pong[static_cast<std::size_t>(slot)] = alloc_mamba();
      request.next_track = 0;
      request.last_track = other_track(0);
    }
  }
  for (const auto& row : rows) {
    if (static_cast<std::int64_t>(row.request->kv.size()) != row.prefix_len)
      throw std::logic_error("extend prefix does not match the request's KV row");
  }
  // One contiguous take in batch order, or a paged extend allocation.
  std::vector<std::int32_t> slots;
  if (paged_) {
    std::vector<HybridCacheRequest*> requests;
    std::vector<std::int64_t> prefix_lens;
    std::vector<std::int64_t> seq_lens;
    for (const auto& row : rows) {
      requests.push_back(row.request);
      prefix_lens.push_back(row.prefix_len);
      seq_lens.push_back(row.prefix_len + row.extend_len);
    }
    slots = alloc_paged_extend(requests, prefix_lens, seq_lens, "Prefill");
  } else {
    std::int64_t total = 0;
    for (const auto& row : rows) total += row.extend_len;
    slots = alloc_kv(total);
  }
  HybridExtendPlan plan;
  std::size_t offset = 0;
  for (const auto& row : rows) {
    auto& request = *row.request;
    std::vector<std::int32_t> loc(slots.begin() + static_cast<std::ptrdiff_t>(offset),
                                  slots.begin() + static_cast<std::ptrdiff_t>(offset + row.extend_len));
    offset += static_cast<std::size_t>(row.extend_len);
    request.kv.insert(request.kv.end(), loc.begin(), loc.end());
    request.kv_committed_len = row.prefix_len + row.extend_len;
    request.extend_end = request.kv_committed_len;
    request.holds_kv = true;
    plan.out_cache_loc.push_back(std::move(loc));
    // Checkpoint the last grid-aligned state of chunks of at least one grid,
    // into the next ping-pong slot.
    const std::int64_t grid = config_.checkpoint_grid;
    // Rows that track nothing name the padding slot, as decode rows do.
    plan.track_slots.push_back(
        tracks_checkpoints() ? request.ping_pong[static_cast<std::size_t>(request.next_track)] : 0);
    if (tracks_checkpoints() && row.extend_len >= grid) {
      std::int64_t track_seqlen = row.prefix_len + row.extend_len;
      std::int64_t aligned = row.prefix_len + row.extend_len / grid * grid;
      request.last_track = request.next_track;
      request.next_track = other_track(request.next_track);
      if (const auto branching = request.branching_seqlen;
          branching && row.prefix_len < *branching && *branching < track_seqlen &&
          (*branching - row.prefix_len) % grid == 0) {
        // Checkpoint the branching point instead.
        track_seqlen = *branching + 1;
        aligned = *branching;
      }
      request.last_track_seqlen = aligned;
      plan.track_seqlens.push_back(track_seqlen);
    } else {
      plan.track_seqlens.push_back(-1);
    }
  }
  // Deferred recurrent-state init: copy-on-write sources, clears.
  for (const auto& row : rows) {
    auto& request = *row.request;
    if (request.cow_src) {
      state_ops_.copy(*request.cow_src, request.mamba);
      request.cow_src.reset();
    } else if (config_.mamba_slots > 0 && request.needs_clear) {
      state_ops_.clear(request.mamba);
    }
    request.needs_clear = false;
  }
  return plan;
}

void HybridPrefixCache::cache_unfinished(HybridCacheRequest& request,
                                         const std::vector<std::int64_t>& key) {
  if (swa_ || config_.mamba_slots == 0) {
    cache_unfinished_swa(request, key);
    return;
  }
  (void)checkpoint_mamba(request, key, false);
}

std::optional<int> HybridPrefixCache::checkpoint_mamba(
    HybridCacheRequest& request, const std::vector<std::int64_t>& key, bool is_finished) {
  const bool extra_buffer = config_.enable_mamba_extra_buffer;
  if (!supports_prefix_sharing() || config_.mamba_slots == 0 ||
      (extra_buffer && !is_finished && !request.last_track_seqlen))
    return std::nullopt;
  // extra_buffer donates a tracking slot. No-buffer copies live state when
  // unfinished and donates it on finish.
  const auto token_ids_len = std::min(
      is_finished ? request.kv_committed_len : request.extend_end,
      static_cast<std::int64_t>(key.size()));
  const auto checkpoint = !extra_buffer
      ? std::optional{std::pair{token_ids_len, 0}}
      : is_finished
      ? select_finished_checkpoint(
            request, std::min(request.kv_committed_len, static_cast<std::int64_t>(key.size())))
      : std::optional{std::pair{*request.last_track_seqlen, request.last_track}};
  if (!checkpoint) return std::nullopt;
  const auto [length, slot_idx] = *checkpoint;
  const auto cache_len = length / config_.page_size * config_.page_size;
  // Below level 3 an unfinished request checkpoints only at its branching
  // point. A deferred checkpoint keeps both tracking histories, so finish can
  // still publish the last one.
  if (!is_finished && config_.hybrid_cache_checkpoints_level < 3 &&
      request.branching_seqlen != std::optional<std::int64_t>{cache_len})
    return std::nullopt;
  auto donated = extra_buffer
      ? request.ping_pong[static_cast<std::size_t>(slot_idx)] : request.mamba;
  if (!is_finished) {
    const auto replacement = try_reclaim_mamba();
    if (!replacement) {
      // No checkpoint under locked state pressure. This clears the tracking
      // history (policy deferral above preserves it). The running request
      // keeps all its existing slots.
      request.last_track_seqlen.reset();
      request.prev_track_seqlen.reset();
      return std::nullopt;
    }
    if (extra_buffer) {
      request.ping_pong[static_cast<std::size_t>(slot_idx)] = *replacement;
    } else {
      donated = *replacement;
      state_ops_.copy(request.mamba, donated);
    }
  }
  std::optional<int> keep_idx;
  if (cache_len > 0) {
    const std::vector<std::int64_t> cached_key(key.begin(), key.begin() + cache_len);
    const std::vector<std::int32_t> value(request.kv.begin(), request.kv.begin() + cache_len);
    const auto inserted = tree_->insert(cached_key, value, donated, request.cache_protected_len,
                                        request.extra_key);
    // Live and finished requests adopt and lock the same inserted path;
    // release frees only the unprotected tail.
    const auto indices = tree_->path_device_indices(inserted.last_node);
    const auto new_len = static_cast<std::int64_t>(indices.size());
    for (std::int64_t i = request.cache_protected_len; i < new_len; ++i)
      request.kv[static_cast<std::size_t>(i)] = indices[static_cast<std::size_t>(i)];
    unlock(request);
    request.lock = tree_->lock(inserted.last_node);
    request.last_node = inserted.last_node;
    request.cache_protected_len = new_len;
    if (!inserted.mamba_exist) keep_idx = slot_idx;
  }
  if (!is_finished) {
    if (!keep_idx) free_mamba_.push_back(donated);
    request.last_track_seqlen.reset();
    request.prev_track_seqlen.reset();
  }
  return keep_idx;
}

HybridDecodePlan HybridPrefixCache::prepare_decode(const std::vector<HybridCacheRequest*>& rows,
                                                  std::span<const std::int64_t> seqlens) {
  if (swa_) [[unlikely]] return prepare_decode_swa(rows, seqlens);
  HybridDecodePlan plan;
  // A row that leaves speculative decoding (native batches it with rows
  // that do not speculate) decodes into the KV its verify steps allocated
  // ahead until that runs out.
  std::vector<bool> ahead(rows.size(), false);
  for (std::size_t i = 0; i < rows.size(); ++i)
    ahead[i] = paged_ && static_cast<std::int64_t>(rows[i]->kv.size()) > rows[i]->kv_committed_len;
  if (paged_) {
    // Over-estimate one new page per row.
    std::vector<std::int64_t> seq_lens;
    std::vector<std::int64_t> last_loc;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto* request = rows[i];
      if (request->kv.empty()) throw std::logic_error("decode row without KV");
      if (ahead[i]) continue;
      seq_lens.push_back(static_cast<std::int64_t>(request->kv.size()) + 1);
      last_loc.push_back(request->kv.back());
    }
    std::vector<std::int64_t> allocated;
    if (!seq_lens.empty()) {
      evict_from_tree_cache(static_cast<std::int64_t>(seq_lens.size()) * config_.page_size);
      const auto out = paged_->alloc_decode(seq_lens, last_loc);
      if (!out)
        throw std::runtime_error("Decode out of memory: need " + std::to_string(seq_lens.size()) +
                                 " tokens, have " + std::to_string(paged_->available_size()));
      allocated.assign(out->begin(), out->end());
    }
    std::size_t next = 0;
    for (std::size_t i = 0; i < rows.size(); ++i)
      plan.out_cache_loc.push_back(
          ahead[i] ? rows[i]->kv[static_cast<std::size_t>(rows[i]->kv_committed_len)]
                   : static_cast<std::int32_t>(allocated[next++]));
  } else {
    plan.out_cache_loc = alloc_kv(static_cast<std::int64_t>(rows.size()));
  }
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto& request = *rows[i];
    if (!ahead[i]) request.kv.push_back(plan.out_cache_loc[i]);
    const std::int64_t seq_len =
        ahead[i] ? request.kv_committed_len + 1 : static_cast<std::int64_t>(request.kv.size());
    request.kv_committed_len = seq_len;
    request.decode_batch_idx += 1;
    plan.seq_lens.push_back(seq_len);
    plan.track_mask.push_back(tracks_checkpoints() && seq_len % config_.track_interval == 0);
    plan.track_mask_next.push_back(tracks_checkpoints() &&
                                   seq_len % config_.track_interval == config_.track_interval - 1);
    plan.track_slots.push_back(request.ping_pong[static_cast<std::size_t>(request.next_track)]);
    plan.track_buffer_indices.push_back(request.next_track);
    plan.decode_batch_idx.push_back(request.decode_batch_idx);
  }
  return plan;
}

void HybridPrefixCache::alloc_for_spec_decode(
    const std::vector<HybridCacheRequest*>& rows,
    const std::vector<std::int64_t>& cur_lens,
    const std::vector<std::int64_t>& nxt_lens) {
  if (rows.size() != cur_lens.size() || rows.size() != nxt_lens.size())
    throw std::invalid_argument("spec decode allocation row counts differ");
  std::int64_t needed = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    if (!rows[i] || cur_lens[i] < 0 ||
        cur_lens[i] != static_cast<std::int64_t>(rows[i]->kv.size()) ||
        nxt_lens[i] < cur_lens[i])
      throw std::invalid_argument("spec decode allocation requires current mapped lengths and no shrink");
    if (nxt_lens[i] - cur_lens[i] > std::numeric_limits<std::int64_t>::max() - needed)
      throw std::overflow_error("spec decode allocation demand overflow");
    needed += nxt_lens[i] - cur_lens[i];
  }
  if (!needed) return;
  std::vector<std::int32_t> slots;
  if (config_.page_size > 1) {
    slots = alloc_paged_extend(rows, cur_lens, nxt_lens, "Decode");
  } else if (swa_) {
    evict_from_tree_cache(needed);
    const auto out = swa_->alloc(needed);
    if (!out) throw std::runtime_error("spec decode out of memory: need " + std::to_string(needed));
    slots.assign(out->begin(), out->end());
  } else {
    slots = alloc_kv(needed);
  }
  std::size_t offset = 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto count = static_cast<std::size_t>(nxt_lens[i] - cur_lens[i]);
    rows[i]->kv.insert(rows[i]->kv.end(), slots.begin() + offset, slots.begin() + offset + count);
    offset += count;
  }
}

HybridVerifyPlan HybridPrefixCache::prepare_verify(const std::vector<HybridCacheRequest*>& rows,
                                                   std::int64_t draft_tokens,
                                                   std::span<const std::int64_t> seqlens) {
  if (swa_) [[unlikely]] return prepare_verify_swa(rows, draft_tokens, seqlens);
  HybridVerifyPlan plan;
  if (paged_ || config_.decode_alloc_reserve > 0) {
    // page_aligned_decode_alloc_lens + alloc_for_spec_decode (DFLASH verify
    // adds the headroom pages between them).
    if (config_.decode_alloc_reserve < draft_tokens)
      throw std::invalid_argument("verify needs decode_alloc_reserve >= draft_tokens");
    std::vector<std::int64_t> cur_lens;
    std::vector<std::int64_t> nxt_lens;
    std::int64_t needed = 0;
    for (auto* request : rows) {
      const auto cur = static_cast<std::int64_t>(request->kv.size());
      const std::int64_t nxt = std::max(
          cur, ceil_to_page(request->kv_committed_len + config_.decode_alloc_reserve,
                            config_.page_size));
      cur_lens.push_back(cur);
      nxt_lens.push_back(nxt);
      needed += nxt - cur;
    }
    add_verify_headroom(rows, nxt_lens, needed);
    if (needed > 0) {
      const std::vector<std::int32_t> slots = paged_
          ? alloc_paged_extend(rows, cur_lens, nxt_lens, "Decode")
          : alloc_kv(needed);
      std::size_t offset = 0;
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto count = static_cast<std::size_t>(nxt_lens[i] - cur_lens[i]);
        rows[i]->kv.insert(rows[i]->kv.end(), slots.begin() + static_cast<std::ptrdiff_t>(offset),
                           slots.begin() + static_cast<std::ptrdiff_t>(offset + count));
        offset += count;
      }
    }
    for (auto* request : rows) {
      const std::int64_t committed = request->kv_committed_len;
      plan.seq_lens.push_back(committed);
      plan.out_cache_loc.emplace_back(request->kv.begin() + committed,
                                      request->kv.begin() + committed + draft_tokens);
      plan.track_slots.push_back(
          request->ping_pong[static_cast<std::size_t>(request->next_track)]);
    }
    return plan;
  }
  for (auto* request : rows) {
    plan.seq_lens.push_back(static_cast<std::int64_t>(request->kv.size()));
    std::vector<std::int32_t> slots = alloc_kv(draft_tokens);
    request->kv.insert(request->kv.end(), slots.begin(), slots.end());
    plan.out_cache_loc.push_back(std::move(slots));
    plan.track_slots.push_back(
        request->ping_pong[static_cast<std::size_t>(request->next_track)]);
  }
  return plan;
}

void HybridPrefixCache::complete_verify(const std::vector<HybridCacheRequest*>& rows,
                                        const HybridVerifyPlan& plan,
                                        const std::vector<std::int64_t>& accept_lens) {
  // Reserved, paged or SWA: the row was allocated ahead (alloc_for_spec_decode)
  // and this step commits the accepted run.
  const bool ahead = paged_.has_value() || swa_.has_value() || config_.decode_alloc_reserve > 0;
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto& request = *rows[i];
    // Allocated ahead: the committed length before this step's accepted run
    // (the plan's is stale when the next step was prepared first).
    const std::int64_t pre = ahead ? request.kv_committed_len : plan.seq_lens[i];
    const std::int64_t post = pre + accept_lens[i];
    request.kv_committed_len = post;
    if (!ahead) {
      // Rejected draft positions give their slots back.
      for (auto slot = request.kv.begin() + post; slot != request.kv.end(); ++slot)
        free_kv_.push_back(*slot);
      request.kv.resize(static_cast<std::size_t>(post));
    }
    if (tracks_checkpoints() && pre / config_.track_interval != post / config_.track_interval) {
      request.prev_track_seqlen = request.last_track_seqlen;
      request.last_track = request.next_track;
      request.last_track_seqlen = post / config_.track_interval * config_.track_interval;
      request.next_track = other_track(request.next_track);
    }
  }
}

void HybridPrefixCache::complete_decode(const std::vector<HybridCacheRequest*>& rows,
                                        const HybridDecodePlan& plan) {
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto& request = *rows[i];
    const std::int64_t lookahead = request.decode_batch_idx - plan.decode_batch_idx[i];
    if (lookahead != 0 && lookahead != 1)
      throw std::logic_error("decode result lookahead " + std::to_string(lookahead) +
                             ": overlap advanced more than one decode step");
    // A completed boundary records its checkpoint; the boundary known for
    // the step the next forward runs flips the ping-pong index.
    if (plan.track_mask[i]) {
      request.prev_track_seqlen = request.last_track_seqlen;
      request.last_track = plan.track_buffer_indices[i];
      request.last_track_seqlen = plan.seq_lens[i];
    }
    if (lookahead == 0 ? plan.track_mask[i] : plan.track_mask_next[i])
      request.next_track = other_track(request.next_track);
  }
}

std::optional<std::pair<std::int64_t, int>> HybridPrefixCache::select_finished_checkpoint(
    const HybridCacheRequest& request, std::int64_t token_ids_len) const {
  // A state cannot be truncated with the key. Only a named older checkpoint
  // can replace a latest checkpoint that overshot the retained token sequence.
  const auto length = request.last_track_seqlen.value_or(0);
  if (length <= token_ids_len) return std::pair{length, request.last_track};
  if (config_.mamba_track_slots != 2 || !request.prev_track_seqlen ||
      *request.prev_track_seqlen > token_ids_len)
    return std::nullopt;
  return std::pair{*request.prev_track_seqlen, other_track(request.last_track)};
}

std::optional<std::int32_t> HybridPrefixCache::release(
    HybridCacheRequest& request, const std::vector<std::int64_t>& key,
    bool insert, bool retain_working_slot) {
  if (swa_) [[unlikely]] {
    release_swa(request, key, insert);
    return std::nullopt;
  }
  // Checkpoint both allocators through the same path, free the unprotected
  // tail, unlock, and release remaining state.
  if (insert && config_.mamba_slots == 0)
    checkpoint_tokens(request, key, request.kv_committed_len, true);
  const auto keep_idx = insert ? checkpoint_mamba(request, key, true) : std::nullopt;
  const auto committed = request.kv_committed_len;
  const auto allocated = static_cast<std::int64_t>(request.kv.size());
  if (paged_) {
    free_kv_row(request, {{request.cache_protected_len, committed}});
  } else if (request.cache_protected_len < allocated) {
    free_kv_.insert(free_kv_.end(), request.kv.begin() + request.cache_protected_len,
                   request.kv.end());
  }
  unlock(request);
  const auto retained_slot = release_mamba(request, keep_idx, retain_working_slot);
  if (paged_) {
    // Speculative KV allocated ahead.
    const auto start = ceil_to_page(committed, config_.page_size);
    if (start < allocated) free_kv_row(request, {{start, allocated}});
  }
  request = HybridCacheRequest{.extra_key = std::move(request.extra_key)};
  return retained_slot;
}

// ---------------------------------------------------------------- FULL + SWA

HybridExtendPlan HybridPrefixCache::prepare_extend_swa(const std::vector<HybridExtendRow>& rows) {
  // The window eviction frees nothing for an extend batch of a radix cache
  // (only disabled prefix sharing evicts on extend), so its empty free group
  // is not opened then.
  for (const auto& row : rows) {
    if (static_cast<std::int64_t>(row.request->kv.size()) != row.prefix_len)
      throw std::logic_error("extend prefix does not match the request's KV row");
  }
  if (!supports_prefix_sharing()) maybe_evict_swa_extend(rows);
  // One take in batch order, or a paged extend allocation, from both pools.
  std::vector<std::int32_t> slots;
  if (config_.page_size > 1) {
    std::vector<HybridCacheRequest*> requests;
    std::vector<std::int64_t> prefix_lens;
    std::vector<std::int64_t> seq_lens;
    for (const auto& row : rows) {
      requests.push_back(row.request);
      prefix_lens.push_back(row.prefix_len);
      seq_lens.push_back(row.prefix_len + row.extend_len);
    }
    slots = alloc_paged_extend(requests, prefix_lens, seq_lens, "Prefill");
  } else {
    std::int64_t total = 0;
    for (const auto& row : rows) total += row.extend_len;
    evict_from_tree_cache(total);
    const auto out = swa_->alloc(total);
    if (!out)
      throw std::runtime_error("Out of memory: need " + std::to_string(total) +
                               " tokens, have " + std::to_string(swa_->available_size()));
    slots.assign(out->begin(), out->end());
  }
  HybridExtendPlan plan;
  std::size_t offset = 0;
  for (const auto& row : rows) {
    auto& request = *row.request;
    const auto first = slots.begin() + static_cast<std::ptrdiff_t>(offset);
    std::vector<std::int32_t> loc(first, first + static_cast<std::ptrdiff_t>(row.extend_len));
    offset += static_cast<std::size_t>(row.extend_len);
    request.kv.insert(request.kv.end(), loc.begin(), loc.end());
    request.kv_committed_len = row.prefix_len + row.extend_len;
    request.extend_end = request.kv_committed_len;
    request.holds_kv = true;
    // One more extend batch prepared, counted after its allocation.
    request.extend_batch_idx += 1;
    plan.out_cache_loc.push_back(std::move(loc));
    // Nothing is tracked (no recurrent layers).
    plan.track_slots.push_back(0);
    plan.track_seqlens.push_back(-1);
  }
  return plan;
}

void HybridPrefixCache::free_swa_out_of_window_slots(HybridCacheRequest& request,
                                                     std::int64_t pre_len) {
  if (!request.holds_kv) return;
  const std::int64_t page = config_.page_size;
  if (request.cache_protected_len % page != 0)
    throw std::logic_error("cache_protected_len must be page aligned");
  const std::int64_t window = *config_.sliding_window_size;
  // Check the retirement interval against the old frontier before applying
  // the protected-prefix floor.
  if (pre_len - window < request.swa_evicted_seqlen + 1) return;
  // The floor is the tree-owned prefix (no prefill-aware SWA floor).
  request.swa_evicted_seqlen = std::max(request.swa_evicted_seqlen, request.cache_protected_len);
  // Round the retained window up to complete pages. A prefix-sharing leaf
  // must retain a full live window, including when the configured window is
  // not a multiple of page_size.
  const std::int64_t threshold =
      !supports_prefix_sharing() ? pre_len - window
                                : pre_len - ceil_to_page(std::max(window, page), page);
  std::int64_t next = std::max(request.swa_evicted_seqlen, threshold);
  if (page > 1) next = next / page * page;
  if (next > request.swa_evicted_seqlen) {
    const std::vector<std::int64_t> slots(request.kv.begin() + request.swa_evicted_seqlen,
                                          request.kv.begin() + next);
    swa_->free_swa_segment(slots, request.swa_evicted_seqlen);
    request.swa_evicted_seqlen = next;
  }
}

void HybridPrefixCache::maybe_evict_swa_decode(const std::vector<HybridCacheRequest*>& rows,
                                               std::span<const std::int64_t> seqlens) {
  // For a decode batch, before its allocation.
  if (seqlens.size() != rows.size())
    throw std::invalid_argument("a sliding-window decode step needs every row's seqlen");
  const std::int64_t window = *config_.sliding_window_size;
  swa_->free_group_begin();
  for (std::size_t i = 0; i < rows.size(); ++i) {
    HybridCacheRequest& request = *rows[i];
    // Not on the first decode step (under overlap the prefill is still
    // running), and only once an interval's tokens have left the window.
    if (request.decode_batch_idx >= 1 && request.holds_kv &&
        seqlens[i] - 1 - window >= request.swa_evicted_seqlen + kSwaEvictionInterval)
      free_swa_out_of_window_slots(request, seqlens[i] - 1);
  }
  swa_->free_group_end();
}

void HybridPrefixCache::maybe_evict_swa_extend(const std::vector<HybridExtendRow>& rows) {
  // An extend batch with disabled prefix sharing.
  swa_->free_group_begin();
  for (const auto& row : rows) {
    HybridCacheRequest& request = *row.request;
    std::int64_t pre_len = row.prefix_len;
    if (config_.enable_overlap) {
      // The request's previous extend batch may still be running.
      if (request.extend_batch_idx < 2) continue;
      if (config_.chunked_prefill_size > 0) pre_len -= config_.chunked_prefill_size;
    }
    free_swa_out_of_window_slots(request, pre_len);
  }
  swa_->free_group_end();
}

void HybridPrefixCache::add_verify_headroom(const std::vector<HybridCacheRequest*>& rows,
                                            std::vector<std::int64_t>& nxt_lens,
                                            std::int64_t& needed) const {
  // DFLASH verify headroom: whole pages beyond the page-aligned need, taken
  // only when the static pools have room (available_size() >= tokens, no
  // eviction).
  const std::int64_t pages = spec_decode_headroom_pages(config_.spec_decode_headroom_pages, false);
  if (pages == 0) return;
  if (config_.req_to_token_row_capacity <= 0)
    throw std::invalid_argument("speculative decode headroom needs req_to_token_row_capacity");
  DecodeAllocLengths plan;
  plan.nxt_kv_lens = nxt_lens;
  plan.num_needed_tokens = needed;
  std::vector<std::int64_t> committed;
  committed.reserve(rows.size());
  for (const auto* request : rows) committed.push_back(request->kv_committed_len);
  add_spec_decode_headroom_pages(plan, committed, config_.decode_alloc_reserve, config_.page_size,
      config_.req_to_token_row_capacity, pages, [this](std::int64_t tokens) {
        return (swa_ ? swa_->available_size() : available_kv()) >= tokens;
      });
  nxt_lens = std::move(plan.nxt_kv_lens);
  needed = plan.num_needed_tokens;
}

HybridVerifyPlan HybridPrefixCache::prepare_verify_swa(const std::vector<HybridCacheRequest*>& rows,
                                                       std::int64_t draft_tokens,
                                                       std::span<const std::int64_t> seqlens) {
  // The decode arm of the window eviction, then page_aligned_decode_alloc_lens
  // with reserve decode_alloc_reserve (2 x the verify window), the DFLASH
  // verify headroom pages (add_verify_headroom) and
  // alloc_for_spec_decode from both pools.
  if (config_.decode_alloc_reserve < draft_tokens)
    throw std::invalid_argument("speculative verify needs decode_alloc_reserve >= draft_tokens");
  maybe_evict_swa_decode(rows, seqlens);
  std::vector<std::int64_t> cur_lens;
  std::vector<std::int64_t> nxt_lens;
  std::int64_t needed = 0;
  for (const auto* request : rows) {
    const auto cur = static_cast<std::int64_t>(request->kv.size());
    const std::int64_t nxt = std::max(
        cur, ceil_to_page(request->kv_committed_len + config_.decode_alloc_reserve,
                          config_.page_size));
    cur_lens.push_back(cur);
    nxt_lens.push_back(nxt);
    needed += nxt - cur;
  }
  add_verify_headroom(rows, nxt_lens, needed);
  if (needed > 0) {
    // A plain take at page 1, else a paged extend allocation (an extra page
    // per row, every row of the batch, for its eviction).
    std::vector<std::int32_t> slots;
    if (config_.page_size > 1) {
      slots = alloc_paged_extend(rows, cur_lens, nxt_lens, "Decode");
    } else {
      evict_from_tree_cache(needed);
      const auto out = swa_->alloc(needed);
      if (!out)
        throw std::runtime_error("Out of memory: need " + std::to_string(needed) +
                                 " tokens, have " + std::to_string(swa_->available_size()));
      slots.assign(out->begin(), out->end());
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const auto count = static_cast<std::size_t>(nxt_lens[i] - cur_lens[i]);
      rows[i]->kv.insert(rows[i]->kv.end(), slots.begin() + static_cast<std::ptrdiff_t>(offset),
                         slots.begin() + static_cast<std::ptrdiff_t>(offset + count));
      offset += count;
    }
  }
  HybridVerifyPlan plan;
  for (auto* request : rows) {
    request->decode_batch_idx += 1;
    // The verify positions from the committed length.
    const std::int64_t committed = request->kv_committed_len;
    plan.seq_lens.push_back(committed);
    plan.out_cache_loc.emplace_back(request->kv.begin() + committed,
                                    request->kv.begin() + committed + draft_tokens);
    plan.track_slots.push_back(0);
  }
  return plan;
}

HybridDecodePlan HybridPrefixCache::prepare_decode_swa(const std::vector<HybridCacheRequest*>& rows,
                                                       std::span<const std::int64_t> seqlens) {
  // The window eviction, then a plain or paged decode allocation from both
  // pools. A row a verify step allocated ahead for does not take plain decode
  // steps.
  for (const auto* request : rows) {
    if (static_cast<std::int64_t>(request->kv.size()) != request->kv_committed_len)
      throw std::logic_error("a decode step on a row with KV allocated ahead");
  }
  maybe_evict_swa_decode(rows, seqlens);
  HybridDecodePlan plan;
  const auto count = static_cast<std::int64_t>(rows.size());
  std::optional<std::vector<std::int64_t>> out;
  if (config_.page_size > 1) {
    std::vector<std::int64_t> seq_lens;
    std::vector<std::int64_t> last_loc;
    for (const auto* request : rows) {
      if (request->kv.empty()) throw std::logic_error("decode row without KV");
      seq_lens.push_back(static_cast<std::int64_t>(request->kv.size()) + 1);
      last_loc.push_back(request->kv.back());
    }
    evict_from_tree_cache(count * config_.page_size);
    out = swa_->alloc_decode(seq_lens, last_loc);
  } else {
    evict_from_tree_cache(count);
    out = swa_->alloc(count);
  }
  if (!out)
    throw std::runtime_error("Decode out of memory: need " + std::to_string(count) +
                             " tokens, have " + std::to_string(swa_->available_size()));
  plan.out_cache_loc.assign(out->begin(), out->end());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    auto& request = *rows[i];
    request.kv.push_back(plan.out_cache_loc[i]);
    const auto seq_len = static_cast<std::int64_t>(request.kv.size());
    request.kv_committed_len = seq_len;
    request.decode_batch_idx += 1;
    plan.seq_lens.push_back(seq_len);
    plan.track_mask.push_back(false);
    plan.track_mask_next.push_back(false);
    plan.track_slots.push_back(0);
    plan.track_buffer_indices.push_back(request.next_track);
    plan.decode_batch_idx.push_back(request.decode_batch_idx);
  }
  return plan;
}

std::int64_t HybridPrefixCache::prepare_swa_insert(const HybridCacheRequest& request,
                                                   InsertParams& params,
                                                   std::int64_t token_ids_len) const {
  // An evicted prefix inserts as tombstones; a branching point above the
  // protected prefix caps the insert there.
  params.set_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA, request.swa_evicted_seqlen);
  const std::optional<std::int64_t> branching = request.swa_branching_seqlen;
  if (!branching || *branching <= request.cache_protected_len) return token_ids_len;
  if (*branching > token_ids_len) return token_ids_len;
  params.swa_branching_seqlen = *branching;
  return *branching;
}

void HybridPrefixCache::free_kv_row_swa(
    const HybridCacheRequest& request,
    const std::vector<std::pair<std::int64_t, std::int64_t>>& ranges) {
  // free_kv_row_segments split at the floor.
  std::vector<std::vector<std::int64_t>> rows;
  rows.reserve(ranges.size());
  std::vector<BaseTokenToKVPoolAllocator::FreeSegment> segments;
  for (const auto& [start, end] : ranges) {
    const std::int64_t stop = std::max(start, end);
    rows.emplace_back(request.kv.begin() + start, request.kv.begin() + stop);
    segments.push_back({rows.back(), start});
  }
  free_kv_row_segments(*swa_, segments, request.swa_evicted_seqlen);
}

void HybridPrefixCache::cache_unfinished_swa(HybridCacheRequest& request,
                                             const std::vector<std::int64_t>& key) {
  checkpoint_tokens(request, key, request.extend_end, false);
}

void HybridPrefixCache::free_unfinished_window(HybridCacheRequest& request,
                                               std::int64_t key_len) {
  // Otherwise a chunk's slots would wait for the window eviction at the next
  // extend, or a decoder's second decode step, which a prefilling rank does
  // not run, and shrink the next admission's SWA budget until then. Freeing
  // here, as the insert path does, frees no more than the next extend would:
  // page_floor(end - 1 - window) <= page_floor(end - window).
  if (!swa_) return;
  const std::int64_t end = std::min(request.extend_end, key_len);
  if (end > 0) free_swa_out_of_window_slots(request, end - 1);
}

void HybridPrefixCache::checkpoint_tokens(HybridCacheRequest& request,
                                      const std::vector<std::int64_t>& key,
                                      std::int64_t up_to, bool is_finished) {
  // Both live and finished requests adopt the inserted path and transfer
  // their lock before release.
  if (!supports_prefix_sharing()) return;
  const std::int64_t token_ids_len =
      std::min<std::int64_t>(up_to, static_cast<std::int64_t>(key.size()));
  InsertParams params;
  params.extra_key = request.extra_key;
  params.prev_prefix_len = request.cache_protected_len;
  const std::int64_t effective = prepare_swa_insert(request, params, token_ids_len);
  // Free what left the window of the key before inserting it.
  if (swa_ && !is_finished) free_swa_out_of_window_slots(request, effective - 1);
  params.set_evicted_seqlen(qvac_grid::unified_cache::ComponentType::SWA, request.swa_evicted_seqlen);
  if (effective <= 0) return;
  const std::int64_t page = config_.page_size;
  const std::int64_t aligned = effective / page * page;
  const std::vector<std::int64_t> cached_key(key.begin(), key.begin() + aligned);
  params.key = cached_key;
  params.value =
      std::span<const std::int32_t>(request.kv.data(), static_cast<std::size_t>(aligned));
  const UnifiedInsertResult inserted = tree_->insert(params);
  // Checkpoint ownership follows the inserted path, even when a new match
  // would stop before it because its SWA window is no longer reusable.
  const auto indices = tree_->path_device_indices(inserted.last_node);
  const auto new_len = static_cast<std::int64_t>(indices.size());
  if (request.cache_protected_len > new_len + page - 1)
    throw std::logic_error("cache_unfinished_req: cache_protected_len " +
                           std::to_string(request.cache_protected_len) + " > inserted path " +
                           std::to_string(new_len) + " + page_size - 1 (page-aligned length " +
                           std::to_string(aligned) + ")");
  if (new_len != aligned)
    throw std::logic_error("checkpoint: inserted path length differs from the page-aligned key");
  if (inserted.prefix_len > new_len)
    throw std::logic_error("cache_unfinished_req: insert prefix " +
                           std::to_string(inserted.prefix_len) + " > inserted path " +
                           std::to_string(new_len));
  for (std::int64_t i = request.cache_protected_len; i < new_len; ++i)
    request.kv[static_cast<std::size_t>(i)] = indices[static_cast<std::size_t>(i)];
  unlock(request);
  request.lock = tree_->lock(inserted.last_node);
  request.last_node = inserted.last_node;
  request.cache_protected_len = new_len;
  // An inserted branch is done; free the slots that left the window of the
  // forward key.
  if (inserted.swa_branch_inserted) {
    request.swa_branching_seqlen.reset();
    if (swa_ && !is_finished) free_swa_out_of_window_slots(request, token_ids_len - 1);
  }
}

void HybridPrefixCache::release_swa(HybridCacheRequest& request,
                                    const std::vector<std::int64_t>& key, bool insert) {
  // Checkpoint, free the unprotected row, unlock.
  if (!request.holds_kv) {
    unlock(request);
    request = HybridCacheRequest{.extra_key = std::move(request.extra_key)};
    return;
  }
  const std::int64_t committed = request.kv_committed_len;
  if (insert) checkpoint_tokens(request, key, committed, true);
  // The checkpoint moved all adopted KV into the protected prefix. Release
  // the remaining request-owned tail exactly once, split at the SWA floor.
  free_kv_row_swa(request, {{request.cache_protected_len, committed}});
  unlock(request);
  // The KV a verify step allocated ahead, from the page after the committed
  // length (that page went with the free above), split at the floor.
  const std::int64_t start = ceil_to_page(committed, config_.page_size);
  const auto end = static_cast<std::int64_t>(request.kv.size());
  if (start < end) free_kv_row_swa(request, {{start, end}});
  request = HybridCacheRequest{.extra_key = std::move(request.extra_key)};
}

void HybridPrefixCache::release_mamba_slot(std::int32_t slot) {
  free_mamba_.push_back(slot);
}

std::optional<std::int32_t> HybridPrefixCache::release_mamba(
    const HybridCacheRequest& request, std::optional<int> keep_idx,
    bool retain_working_slot) {
  // Mamba cleanup keeps the exact slot selected before insertion, including
  // the older slot used after a latest-checkpoint overshoot.
  std::optional<std::int32_t> retained_slot;
  if (request.mamba >= 0 && (config_.enable_mamba_extra_buffer || !keep_idx)) {
    if (retain_working_slot)
      retained_slot = request.mamba;
    else
      release_mamba_slot(request.mamba);
  }
  // Every tracking slot but the kept one.
  if (request.ping_pong[0] >= 0) {
    for (std::int64_t slot = 0; slot < config_.mamba_track_slots; ++slot)
      if (!keep_idx || slot != *keep_idx)
        release_mamba_slot(request.ping_pong[static_cast<std::size_t>(slot)]);
  }
  return retained_slot;
}

}  // namespace qvac_grid
