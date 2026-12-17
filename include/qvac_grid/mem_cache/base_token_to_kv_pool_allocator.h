#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/kv_demand.h"

namespace qvac_grid {

// The interface the scheduler and the prefix caches use for every token-to-KV
// allocator (TokenToKVPoolAllocator at page size 1, PagedTokenToKVPoolAllocator
// above it, SWATokenToKVPoolAllocator for hybrid sliding-window models), with
// default implementations of the full-only and segment frees.
//
// free_page_ids is declared here because the SWA allocator calls it on its
// sub-allocators; only TokenToKVPoolAllocator and PagedTokenToKVPoolAllocator
// implement it.
class BaseTokenToKVPoolAllocator {
 public:
  // One (free_index, start_pos) pair of free_segments: kv_row[start_pos :
  // start_pos + free_index.size()] of one request.
  struct FreeSegment {
    std::span<const std::int64_t> free_index;
    std::int64_t start_pos = 0;
  };

  BaseTokenToKVPoolAllocator() = default;
  BaseTokenToKVPoolAllocator(const BaseTokenToKVPoolAllocator&) = default;
  BaseTokenToKVPoolAllocator& operator=(const BaseTokenToKVPoolAllocator&) = default;
  BaseTokenToKVPoolAllocator(BaseTokenToKVPoolAllocator&&) = default;
  BaseTokenToKVPoolAllocator& operator=(BaseTokenToKVPoolAllocator&&) = default;
  virtual ~BaseTokenToKVPoolAllocator() = default;

  [[nodiscard]] virtual std::int64_t size() const noexcept = 0;
  [[nodiscard]] virtual std::int64_t size_full() const noexcept { return size(); }
  [[nodiscard]] virtual std::int64_t page_size() const noexcept = 0;
  [[nodiscard]] virtual std::int64_t available_size() const noexcept = 0;
  // Free capacity of the owner pool on its own. The owner is FULL even when
  // available_size() is the minimum over FULL and a window.
  [[nodiscard]] virtual std::int64_t owner_available_size() const noexcept {
    return available_size();
  }
  [[nodiscard]] virtual std::vector<std::string> window_pool_names() const { return {}; }
  [[nodiscard]] virtual std::int64_t window_available_size(const std::string& name) const {
    throw std::invalid_argument("no window pool " + name);
  }
  [[nodiscard]] virtual std::pair<std::int64_t, std::int64_t>
  window_capacity_and_available(const std::string& name) const {
    throw std::invalid_argument("no window pool " + name);
  }
  [[nodiscard]] virtual std::string debug_print() const { return ""; }

  [[nodiscard]] virtual std::optional<std::vector<std::int64_t>> alloc(std::int64_t need_size) = 0;
  [[nodiscard]] virtual std::optional<std::vector<std::int64_t>> alloc_extend(
      std::span<const std::int64_t> /*prefix_lens*/, std::span<const std::int64_t> /*seq_lens*/,
      std::span<const std::int64_t> /*last_loc*/, std::int64_t /*extend_num_tokens*/) {
    throw std::logic_error("alloc_extend is only for paged allocator");
  }
  [[nodiscard]] virtual std::optional<std::vector<std::int64_t>> alloc_decode(
      std::span<const std::int64_t> /*seq_lens*/, std::span<const std::int64_t> /*last_loc*/) {
    throw std::logic_error("alloc_decode is only for paged allocator");
  }

  virtual void free(std::span<const std::int64_t> free_index) = 0;
  // Exactly these pages; no page twice.
  virtual void free_page_ids(std::span<const std::int64_t> /*page_ids*/) {
    throw std::logic_error("free_page_ids is only for single-pool allocators");
  }
  // Full-attention slots whose paired SWA slots the caller already released.
  // A single pool has no SWA peer, so this is a plain free().
  virtual void free_full(std::span<const std::int64_t> free_index) { free(free_index); }
  // kv_row[start_pos : start_pos + n] of one request. In page units the
  // segment is [start_pos / ps, ceil(end / ps)): start_pos sits on a page
  // boundary, the end may fall mid-page, and the whole last page is released.
  virtual void free_segment(std::span<const std::int64_t> free_index, std::int64_t start_pos) {
    check_segment_start(start_pos);
    free(free_index);
  }
  // free_full() for a kv-row segment; same start-alignment contract as
  // free_segment().
  virtual void free_full_segment(std::span<const std::int64_t> free_index,
                                 std::int64_t start_pos) {
    check_segment_start(start_pos);
    free_full(free_index);
  }
  // Several segments of one request's kv row: starts are page-aligned and
  // consecutive page ranges do not overlap, so every page is released once.
  void free_segments(std::span<const FreeSegment> segments) {
    PageDisjoint disjoint{page_size(), std::nullopt};
    for (const FreeSegment& segment : segments) {
      if (disjoint.next(segment)) free_segment(segment.free_index, segment.start_pos);
    }
  }
  // free_segments() for the full side alone; see free_full().
  void free_full_segments(std::span<const FreeSegment> segments) {
    PageDisjoint disjoint{page_size(), std::nullopt};
    for (const FreeSegment& segment : segments) {
      if (disjoint.next(segment)) free_full_segment(segment.free_index, segment.start_pos);
    }
  }

  // Frees between begin and end are released together at end; groups do not
  // nest.
  virtual void free_group_begin() = 0;
  virtual void free_group_end() = 0;
  virtual void clear() = 0;

 protected:
  void check_segment_start(std::int64_t start_pos) const {
    if (start_pos % page_size() != 0) {
      throw std::invalid_argument("segment start " + std::to_string(start_pos) +
                                  " is not page-aligned");
    }
  }

 private:
  // Checked lazily: each segment is checked when the loop reaches it, after
  // the ones before it were freed. next() is false for an empty segment and
  // throws when one shares a page with the previous.
  struct PageDisjoint {
    std::int64_t page_size;
    std::optional<std::int64_t> prev_end;

    bool next(const FreeSegment& segment) {
      const auto n = static_cast<std::int64_t>(segment.free_index.size());
      if (n == 0) return false;
      if (prev_end.has_value() && segment.start_pos / page_size <= (*prev_end - 1) / page_size) {
        throw std::invalid_argument("segment at " + std::to_string(segment.start_pos) +
                                    " shares a page with the one ending at " +
                                    std::to_string(*prev_end));
      }
      prev_end = segment.start_pos + n;
      return true;
    }
  };
};

// Frees ascending, disjoint (kv_indices, start_pos) segments of one request's
// kv row, split at the SWA eviction floor. Below the floor the SWA peers are
// already gone (window eviction, or the unmapped prefix of an SWA-tail
// allocation), so that part goes to free_full_segments and the rest to
// free_segments.
inline void free_kv_row_segments(BaseTokenToKVPoolAllocator& allocator,
                                 std::span<const BaseTokenToKVPoolAllocator::FreeSegment> segments,
                                 std::int64_t swa_evicted_seqlen) {
  using Segment = BaseTokenToKVPoolAllocator::FreeSegment;
  std::vector<Segment> swa_dead;
  std::vector<Segment> swa_alive;
  for (const Segment& segment : segments) {
    const auto num_indices = static_cast<std::int64_t>(segment.free_index.size());
    if (num_indices == 0) continue;
    const std::int64_t num_dead =
        std::min(std::max<std::int64_t>(swa_evicted_seqlen - segment.start_pos, 0), num_indices);
    if (num_dead > 0) {
      swa_dead.push_back({segment.free_index.first(static_cast<std::size_t>(num_dead)),
                          segment.start_pos});
    }
    if (num_dead < num_indices) {
      swa_alive.push_back({segment.free_index.subspan(static_cast<std::size_t>(num_dead)),
                           segment.start_pos + num_dead});
    }
  }
  if (!swa_dead.empty() && !swa_alive.empty() &&
      swa_evicted_seqlen % allocator.page_size() != 0) {
    // The two sides are separate calls, so neither one's page-disjointness
    // check sees a floor that splits a page between them.
    throw std::invalid_argument("SWA eviction floor " + std::to_string(swa_evicted_seqlen) +
                                " splits a page (page_size " +
                                std::to_string(allocator.page_size()) + ")");
  }
  if (!swa_dead.empty()) allocator.free_full_segments(swa_dead);
  if (!swa_alive.empty()) allocator.free_segments(swa_alive);
}

}  // namespace qvac_grid
