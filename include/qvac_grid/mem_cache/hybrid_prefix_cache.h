#pragma once

#include "qvac_grid/mem_cache/paged_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/swa_token_to_kv_pool_allocator.h"
#include "qvac_grid/mem_cache/unified_radix_cache.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace qvac_grid {

struct HostStackDeviceAllocator;

// The request-side cache state for hybrid models: full attention + recurrent
// layers with extra_buffer and overlap scheduling's two ping-pong track slots
// (absent with no_buffer) (the req_to_token row, the working recurrent slot,
// the checkpoint bookkeeping), or full + sliding-window attention layers (the
// row, the SWA eviction cursor and branching point).
struct HybridCacheRequest {
  // req_to_token row: the KV slot of every allocated token
  // (kv_allocated_len = kv.size()). Slots below cache_protected_len belong
  // to the radix tree.
  std::vector<std::int32_t> kv;
  // kv_committed_len: tokens whose KV is final. Below kv.size() only while
  // paged speculative decoding has allocated ahead.
  std::int64_t kv_committed_len = 0;
  std::int64_t cache_protected_len = 0;
  std::int32_t mamba = -1;  // working recurrent slot
  std::array<std::int32_t, 2> ping_pong{-1, -1};
  int next_track = 0;
  int last_track = 1;
  std::optional<std::int64_t> last_track_seqlen;  // latest checkpoint length
  // Length of the other slot's named checkpoint; unset after donation.
  std::optional<std::int64_t> prev_track_seqlen;
  std::optional<std::int64_t> branching_seqlen;   // mamba_branching_seqlen
  std::optional<std::int32_t> cow_src;             // copy-on-write source slot
  bool needs_clear = false;                        // working slot to clear
  std::optional<RadixNodeId> last_node;            // locked while admitted
  // Owns the anchor and acquire receipt, including an early SWA release.
  std::optional<TreeLock> lock;
  std::int64_t decode_batch_idx = 0;               // decode steps prepared
  // Extend batches prepared (maybe_evict_swa_extend reads it under overlap
  // scheduling).
  std::int64_t extend_batch_idx = 0;
  std::int64_t cached_tokens = 0;                  // radix hit of the last admission
  RadixNodeId best_match_node = 0;
  std::int64_t host_hit_length = 0;
  std::int64_t mamba_host_hit_length = 0;
  std::array<std::int64_t, unified_cache::kNumComponentTypes> window_host_hit_lengths{};
  // req.kv.holds_kv: a req_to_token row is registered (from the first
  // extend until release).
  bool holds_kv = false;
  // req.extend_range.end of its last extend: the fill length, the tokens
  // cache_unfinished inserts.
  std::int64_t extend_end = 0;
  // SWA (sliding-window layers): the cursor below which (from
  // cache_protected_len) the request's SWA slots are freed, and the SWA
  // branching point from its match.
  std::int64_t swa_evicted_seqlen = 0;
  std::optional<std::int64_t> swa_branching_seqlen;
  // The request's extra_key scopes every radix lookup and checkpoint, across
  // retraction.
  std::string extra_key;
};

// The model's hybrid layout picks the tree components: recurrent slots (a
// hybrid SSM model) give FULL + MAMBA, a sliding window (a hybrid SWA model)
// FULL + SWA over an SWATokenToKVPoolAllocator.
struct HybridPrefixCacheConfig {
  // Full-attention token slots: 1..kv_slots at page_size 1
  // (TokenToKVPoolAllocator), else pages 1..kv_slots / page_size
  // (PagedTokenToKVPoolAllocator); slot or page 0 is padding. With a sliding
  // window both are SWATokenToKVPoolAllocator's full side.
  std::int64_t kv_slots = 0;
  std::int64_t page_size = 1;
  std::int64_t mamba_slots = 0;     // recurrent slots 1..mamba_slots (0 is padding)
  // The SWA layers' window (the model's sliding_window_size) and their pool
  // size in tokens (SWATokenToKVPoolAllocator's size_swa).
  std::optional<std::int64_t> sliding_window_size;
  std::int64_t swa_kv_slots = 0;
  std::int64_t checkpoint_grid = 64;  // lcm(mamba_cache_chunk_size, page_size)
  std::int64_t track_interval = 256;  // lcm(checkpoint grid, mamba_track_interval)
  // 2 (the default): fork/end checkpoints with soft path cap 1; 3: every
  // checkpoint.
  int hybrid_cache_checkpoints_level = 2;
  // !disable_radix_cache. Both modes use UnifiedRadixCache; disabled
  // prefix sharing retains request-owned state and window retirement.
  bool enable_radix = true;
  // No-buffer checkpoints copy live state on unfinished caching and donate
  // it on finish; no ping-pong tracking slots. Requires page size 1.
  bool enable_mamba_extra_buffer = true;
  // Ping-pong tracking slots per request: two with overlap scheduling, one
  // without.
  std::int64_t mamba_track_slots = 2;
  // KV a paged (or sliding-window) speculative decode step keeps allocated
  // ahead of kv_committed_len (2 x tokens per decode step).
  std::int64_t decode_alloc_reserve = 0;
  // DFLASH / DSPARK verify steps: the whole pages a verify step that
  // allocates anyway takes beyond its page-aligned need when the pool has
  // room; 0 takes none. They stop at the request table's row width
  // (req_to_token_row_capacity).
  std::int64_t spec_decode_headroom_pages = 0;
  std::int64_t req_to_token_row_capacity = 0;
  // Disabled prefix sharing's extend window eviction (maybe_evict_swa_extend):
  // with overlap scheduling (an extend batch prepared while the previous one
  // runs) a chunked request skips its first two extend batches and frees only
  // below its prefix minus chunked_prefill_size (when positive).
  bool enable_overlap = false;
  std::int64_t chunked_prefill_size = 0;
};

// Recurrent-state operations the model runtime performs for the cache (copy
// a slot, clear a slot), all layers.
struct HybridStateOps {
  std::function<void(std::int32_t src, std::int32_t dst)> copy;
  std::function<void(std::int32_t slot)> clear;
};

// One extend row, in batch order.
struct HybridExtendRow {
  HybridCacheRequest* request = nullptr;
  std::int64_t prefix_len = 0;
  std::int64_t extend_len = 0;
};

struct HybridExtendPlan {
  std::vector<std::vector<std::int32_t>> out_cache_loc;  // per row
  // mamba_track_seqlens (-1 = not tracked) and mamba_track_indices.
  std::vector<std::int64_t> track_seqlens;
  std::vector<std::int32_t> track_slots;
};

// EAGLE target verify (spec v2): draft_tokens KV slots per row for positions
// seq_len .. seq_len + draft_tokens - 1, the pre-verify lengths, and the
// ping-pong slot that receives an interval-crossing state.
struct HybridVerifyPlan {
  std::vector<std::vector<std::int32_t>> out_cache_loc;
  std::vector<std::int64_t> seq_lens;
  std::vector<std::int32_t> track_slots;
};

struct HybridDecodePlan {
  std::vector<std::int32_t> out_cache_loc;
  std::vector<std::int64_t> seq_lens;  // after this step's token
  std::vector<bool> track_mask;        // seq_len % track_interval == 0
  // Overlap scheduling: the next step reaches a boundary
  // (seq_len % track_interval == interval - 1).
  std::vector<bool> track_mask_next;
  std::vector<std::int32_t> track_slots;
  std::vector<int> track_buffer_indices;            // ping-pong index of track_slots
  std::vector<std::int64_t> decode_batch_idx;        // decode steps per row
};

// The request lifecycle over the request table, the KV and recurrent-state
// allocators and UnifiedRadixCache (caching of unfinished and finished
// requests through the components' request hooks).
//
// FULL + MAMBA: recurrent slots and page-1 KV slots are taken FIFO from the
// head of their free lists, frees appended at the tail; above page 1 the KV
// comes from PagedTokenToKVPoolAllocator (page-aligned rows, eviction for
// one extra page per request, page-granular frees).
//
// FULL + SWA: the KV comes from SWATokenToKVPoolAllocator (any page size;
// every full slot paired with an SWA slot); a request frees the SWA slots
// that left its window (free_swa_out_of_window_slots) before each chunk
// insert and, every 128 tokens, while it decodes; its inserts carry its SWA
// floor and branching point, and its frees split at the floor
// (free_kv_row_segments). Speculative verify allocates ahead, after the
// window eviction, and a release frees the KV allocated past the committed
// length. A disabled UnifiedRadixCache shares no prefixes; out-of-window
// frees reach the window boundary, before each extend and, through
// free_unfinished_window, after each extend's result as with the cache on.
class HybridPrefixCache final {
 public:
  HybridPrefixCache(HybridPrefixCacheConfig config, HybridStateOps state_ops);

  // The scheduler brackets the waiting-queue matches with
  // mamba_alloc_group_begin(waiting requests) / mamba_alloc_group_end(): the
  // slots are taken up front (when that many are free), copy-on-write slots
  // come from them, and the unused ones go back to the tail of the free list.
  void mamba_alloc_group_begin(std::int64_t num_reqs);
  void mamba_alloc_group_end();

  // Match `key` (prompt + outputs) up to max_prefix_len and prepare the
  // copy-on-write of the matched recurrent checkpoint. Returns the reusable
  // prefix length.
  std::int64_t match(HybridCacheRequest& request, const std::vector<std::int64_t>& key,
                     std::int64_t max_prefix_len);
  // PrefillAdder's already selected candidate: restore its host hit and
  // append cache-owned FULL slots. A deferred load changes no request row.
  std::optional<std::int64_t> init_load_back(HybridCacheRequest& request);
  // The scheduler did not admit a matched request: return its COW slot.
  void not_admitted(HybridCacheRequest& request);
  // Lock the matched node of an admitted request.
  void admit(HybridCacheRequest& request);
  // A temporary lock on the request's matched node (its receipt releases it).
  [[nodiscard]] DecLockRefParams lock_matched(const HybridCacheRequest& request);
  void unlock_matched(const HybridCacheRequest& request, const DecLockRefParams& receipt);

  // Extend allocation and recurrent tracking slots, then the deferred
  // copy-on-write / clear of new working slots (run before the forward).
  [[nodiscard]] HybridExtendPlan prepare_extend(const std::vector<HybridExtendRow>& rows);
  // cache_unfinished_req after an extend chunk, `key` being prompt +
  // outputs (the fill ids are its first extend_end tokens). FULL + MAMBA:
  // donate the last checkpoint to the tree. FULL + SWA: free the slots that
  // left the window, insert up to the SWA branching point if any. Then
  // re-point the row at the tree's KV and re-lock.
  void cache_unfinished(HybridCacheRequest& request, const std::vector<std::int64_t>& key);
  // In place of cache_unfinished for a row nothing is inserted for (the
  // radix cache is disabled, or the request is not cacheable): FULL + SWA
  // frees the slots that left the window of its first min(extend_end,
  // key_len) tokens, as the insert path does, instead of at its next extend
  // or second decode step, so the next admission sees them. No-op without
  // SWA.
  void free_unfinished_window(HybridCacheRequest& request, std::int64_t key_len);

  // Decode allocation + decode track mask; seq_lens are the lengths after
  // this step's token. With SWA, seqlens holds each row's sequence length
  // (prompt + output tokens) for the window eviction, which runs first.
  [[nodiscard]] HybridDecodePlan prepare_decode(const std::vector<HybridCacheRequest*>& rows,
                                                std::span<const std::int64_t> seqlens = {});
  // Result processing of a decode step. Under overlap scheduling the next
  // step may already be prepared (lookahead 1); the ping-pong index then
  // flips when the result of the step before a boundary is processed.
  void complete_decode(const std::vector<HybridCacheRequest*>& rows, const HybridDecodePlan& plan);

  // Verify allocation for draft_tokens positions per row (the draft layer's
  // KV shares the slots), then the commit of accept_lens[i] of them; a row
  // whose length crossed a track_interval boundary records that checkpoint.
  // With a decode allocation reserve, paged KV or SWA, each row is allocated
  // ahead to kv_committed_len + decode_alloc_reserve rounded up to a page
  // (page_aligned_decode_alloc_lens, alloc_for_spec_decode; DFLASH verify adds
  // spec_decode_headroom_pages when the pool has room), and the slots
  // past the committed length stay allocated until release. With SWA,
  // seqlens holds each row's sequence length for the window eviction, which
  // runs first.
  [[nodiscard]] HybridVerifyPlan prepare_verify(const std::vector<HybridCacheRequest*>& rows,
                                                std::int64_t draft_tokens,
                                                std::span<const std::int64_t> seqlens = {});
  void complete_verify(const std::vector<HybridCacheRequest*>& rows, const HybridVerifyPlan& plan,
                       const std::vector<std::int64_t>& accept_lens);

  // Runs after reservation sizing and SWA eviction. Append physical slots
  // without committing tokens, tracking recurrent checkpoints or advancing
  // decode counters. The scheduler publishes the new suffixes through its
  // existing request-table/stream owner.
  void alloc_for_spec_decode(const std::vector<HybridCacheRequest*>& rows,
                            const std::vector<std::int64_t>& cur_lens,
                            const std::vector<std::int64_t>& nxt_lens);
  // The SWA window eviction that runs before speculative reservation sizing.
  void maybe_evict_swa_for_decode(const std::vector<HybridCacheRequest*>& rows,
                                 std::span<const std::int64_t> seqlens) {
    if (swa_) maybe_evict_swa_decode(rows, seqlens);
  }
  [[nodiscard]] std::int64_t page_size() const noexcept { return config_.page_size; }

  // Result processing runs inside an allocator free group
  // (free_group_begin / free_group_end): its frees are released together at
  // the end. No-op at page 1 without SWA.
  void free_group_begin();
  void free_group_end();
  // Extra-buffer state tracking is enabled (no_buffer still caches live state).
  [[nodiscard]] bool tracks_checkpoints() const noexcept {
    return supports_prefix_sharing() && config_.mamba_slots > 0 &&
           config_.enable_mamba_extra_buffer;
  }
  // No-buffer checkpoints snapshot the live state, which the next forward
  // overwrites.
  [[nodiscard]] bool checkpoints_live_state() const noexcept {
    return supports_prefix_sharing() && config_.mamba_slots > 0 &&
           !config_.enable_mamba_extra_buffer;
  }
  [[nodiscard]] bool has_swa() const noexcept { return swa_.has_value(); }
  [[nodiscard]] bool supports_prefix_sharing() const noexcept {
    return tree_ && tree_->supports_prefix_sharing();
  }

  // Evict until the allocator can serve num_tokens (every allocation does;
  // release_req also calls it after releasing a retracted request).
  void evict_from_tree_cache(std::int64_t num_tokens);
  // The allocator's evict_to_free_tokens for num_tokens, then whether its
  // available_size (with SWA, the smaller pool's) covers them.
  [[nodiscard]] bool check_decode_capacity(std::int64_t num_tokens);

  // Empty tree, allocators back to their initial order. False (nothing
  // changed) while any request holds a lock.
  [[nodiscard]] bool reset();

  // Cache a finished request (insert=true) or release on retract / abort.
  // If the runner still owns the working slot, return it to the caller to
  // release after ending the external sequence.
  std::optional<std::int32_t> release(
      HybridCacheRequest& request, const std::vector<std::int64_t>& key,
      bool insert, bool retain_working_slot = false);
  void release_mamba_slot(std::int32_t slot);

  // Full-attention KV the allocator can hand out (with SWA,
  // full_available_size) and the tree could free.
  [[nodiscard]] std::int64_t available_kv() const noexcept {
    if (paged_) return paged_->available_size();
    if (swa_) [[unlikely]] return swa_->full_available_size();
    return static_cast<std::int64_t>(free_kv_.size());
  }
  [[nodiscard]] std::int64_t evictable_kv() const;
  // SWA KV (swa_available_size, the tree's swa_evictable_size); -1 / 0
  // without SWA.
  [[nodiscard]] std::int64_t available_swa() const noexcept {
    return swa_ ? swa_->swa_available_size() : -1;
  }
  [[nodiscard]] std::int64_t evictable_swa() const;
  [[nodiscard]] std::int64_t available_mamba() const noexcept {
    return static_cast<std::int64_t>(free_mamba_.size());
  }
  [[nodiscard]] std::int64_t evictable_mamba() const;
  [[nodiscard]] const HybridPrefixCacheConfig& config() const noexcept { return config_; }
  // Borrow the same allocator used by request admission, with
  // component-local load-back allocation and rollback.
  // The tree owns the controller, so these callbacks cannot outlive this cache.
  [[nodiscard]] HostStackDeviceAllocator hicache_allocator(unified_cache::ComponentType);
  // Free lists in allocation order (paged: page ids; page 1: slots).
  [[nodiscard]] std::vector<std::int64_t> free_kv_list() const;
  [[nodiscard]] const std::deque<std::int32_t>& free_mamba_list() const noexcept {
    return free_mamba_;
  }
  [[nodiscard]] UnifiedRadixCache* tree() noexcept {
    return tree_ ? &*tree_ : nullptr;
  }
  [[nodiscard]] const UnifiedRadixCache* tree() const noexcept {
    return tree_ ? &*tree_ : nullptr;
  }
  [[nodiscard]] const SWATokenToKVPoolAllocator* swa_allocator() const noexcept {
    return swa_ ? &*swa_ : nullptr;
  }
  [[nodiscard]] SWATokenToKVPoolAllocator* swa_allocator() noexcept {
    return swa_ ? &*swa_ : nullptr;
  }
  // The SWA allocator's full_to_swa_index_mapping (empty without SWA) and
  // its reset and page writes, for the owner of its device mirror.
  [[nodiscard]] std::span<const std::int64_t> full_to_swa_index_mapping() const noexcept {
    return swa_ ? swa_->full_to_swa_index_mapping() : std::span<const std::int64_t>{};
  }
  [[nodiscard]] SwaMappingUpdate take_mapping_update() {
    return swa_ ? swa_->take_mapping_update() : SwaMappingUpdate{};
  }

 private:
  std::vector<std::int32_t> alloc_kv(std::int64_t count);
  // Paged extend allocation for rows growing from prefix_lens to seq_lens.
  std::vector<std::int32_t> alloc_paged_extend(const std::vector<HybridCacheRequest*>& rows,
                                               const std::vector<std::int64_t>& prefix_lens,
                                               const std::vector<std::int64_t>& seq_lens,
                                               const char* what);
  // free_kv_row: ascending, disjoint [start, end) ranges of the row.
  void free_kv_row(const HybridCacheRequest& request,
                   const std::vector<std::pair<std::int64_t, std::int64_t>>& ranges);
  // One recurrent slot: the admission group's next slot, else the free
  // list's head; nullopt when both are empty.
  std::optional<std::int32_t> try_alloc_mamba();
  // Caching may decline when every state is locked.
  std::optional<std::int32_t> try_reclaim_mamba();
  // try_alloc_mamba, else evict_for_alloc one recurrent state and allocate
  // again.
  std::int32_t alloc_mamba();
  // The other ping-pong slot, or the same one when a request tracks into a
  // single slot.
  [[nodiscard]] int other_track(int idx) const noexcept {
    return config_.mamba_track_slots == 2 ? 1 - idx : idx;
  }
  // Release last_node's lock with the request's receipt.
  void unlock(HybridCacheRequest& request);
  [[nodiscard]] std::optional<int> checkpoint_mamba(
      HybridCacheRequest& request, const std::vector<std::int64_t>& key, bool is_finished);
  [[nodiscard]] std::optional<std::pair<std::int64_t, int>> select_finished_checkpoint(
      const HybridCacheRequest& request, std::int64_t token_ids_len) const;
  std::optional<std::int32_t> release_mamba(const HybridCacheRequest& request,
      std::optional<int> keep_idx, bool retain_working_slot);

  // FULL + SWA (see the class comment).
  [[nodiscard]] HybridExtendPlan prepare_extend_swa(const std::vector<HybridExtendRow>& rows);
  [[nodiscard]] HybridDecodePlan prepare_decode_swa(const std::vector<HybridCacheRequest*>& rows,
                                                    std::span<const std::int64_t> seqlens);
  void cache_unfinished_swa(HybridCacheRequest& request, const std::vector<std::int64_t>& key);
  void checkpoint_tokens(HybridCacheRequest& request, const std::vector<std::int64_t>& key,
                      std::int64_t up_to, bool is_finished);
  void release_swa(HybridCacheRequest& request, const std::vector<std::int64_t>& key,
                   bool insert);
  // Free the SWA slots of [swa_evicted_seqlen, threshold) floored to a page,
  // from cache_protected_len up; the retained window is rounded up to whole
  // pages with prefix sharing, and the threshold is pre_len - window with
  // disabled prefix sharing.
  void free_swa_out_of_window_slots(HybridCacheRequest& request, std::int64_t pre_len);
  // SWA window eviction for a decode (or verify) batch, in one free group.
  void maybe_evict_swa_decode(const std::vector<HybridCacheRequest*>& rows,
                              std::span<const std::int64_t> seqlens);
  // SWA window eviction for an extend batch with disabled prefix sharing, in
  // one free group (the radix cache frees nothing there).
  void maybe_evict_swa_extend(const std::vector<HybridExtendRow>& rows);
  // Adds the DFLASH verify headroom pages to a verify step's page-aligned
  // lengths.
  void add_verify_headroom(const std::vector<HybridCacheRequest*>& rows,
                           std::vector<std::int64_t>& nxt_lens, std::int64_t& needed) const;
  // prepare_verify on the SWA allocator.
  [[nodiscard]] HybridVerifyPlan prepare_verify_swa(const std::vector<HybridCacheRequest*>& rows,
                                                    std::int64_t draft_tokens,
                                                    std::span<const std::int64_t> seqlens);
  // The SWA floor and, below the tokens, the branching point the insert stops
  // at; returns the effective cache length.
  std::int64_t prepare_swa_insert(const HybridCacheRequest& request, InsertParams& params,
                                  std::int64_t token_ids_len) const;
  // free_kv_row with SWATokenToKVPoolAllocator: free_kv_row_segments split
  // at the request's SWA floor.
  void free_kv_row_swa(const HybridCacheRequest& request,
                       const std::vector<std::pair<std::int64_t, std::int64_t>>& ranges);

  HybridPrefixCacheConfig config_;
  HybridStateOps state_ops_;
  std::deque<std::int32_t> free_kv_;
  std::optional<PagedTokenToKVPoolAllocator> paged_;
  std::optional<SWATokenToKVPoolAllocator> swa_;
  std::deque<std::int32_t> free_mamba_;
  std::optional<std::deque<std::int32_t>> mamba_alloc_group_;
  std::optional<UnifiedRadixCache> tree_;
};

}  // namespace qvac_grid
