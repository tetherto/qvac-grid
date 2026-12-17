#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

namespace qvac_grid {

// Lengths include the cache-owned prefix, unlike ReqKvInfo.kv_allocated_len;
// callers must supply total mapped row lengths.
struct DecodeAllocLengths {
  std::vector<std::int64_t> cur_kv_lens, nxt_kv_lens;
  std::int64_t num_needed_tokens = 0;
};
[[nodiscard]] DecodeAllocLengths page_aligned_decode_alloc_lens(
    std::span<const std::int64_t> allocated,
    std::span<const std::int64_t> committed,
    std::int64_t reserve, std::int64_t page_size);

// The default spec-decode headroom, in pages.
inline constexpr std::int64_t kSpecDecodeHeadroomPagesDefault = 2;
// The headroom policy, with the configured value resolved at startup. No new
// public flag or process-global environment read here.
[[nodiscard]] std::int64_t spec_decode_headroom_pages(
    std::int64_t configured_pages, bool hisparse);
// Mutates only when the capacity.tokens_fit predicate accepts the complete demand.
// The allocator owns the predicate; this helper never evicts or allocates.
void add_spec_decode_headroom_pages(DecodeAllocLengths&,
    std::span<const std::int64_t> committed, std::int64_t reserve,
    std::int64_t page_size, std::int64_t row_capacity,
    std::int64_t headroom_pages,
    const std::function<bool(std::int64_t)>& tokens_fit);

// Public context limits exclude allocator headroom. alloc_len_per_decode comes
// from the speculative worker (including tree/UNO footprints).
inline std::int64_t req_to_token_capacity(std::int64_t context_length,
                                          std::int64_t page_size,
                                          std::int64_t draft_tokens,
                                          std::int64_t alloc_len_per_decode,
                                          bool uno = false) {
  constexpr auto limit = std::numeric_limits<std::int64_t>::max();
  if (context_length <= 0 || page_size <= 0 || draft_tokens < 0 ||
      alloc_len_per_decode < 0 || draft_tokens > limit - 4 ||
      alloc_len_per_decode > (limit - (page_size - 1)) / 2)
    throw std::invalid_argument("invalid request-to-token capacity inputs");
  auto extra = 4 + draft_tokens;
  if (alloc_len_per_decode > 0 && (page_size > 1 || uno))
    extra = std::max(extra, 2 * alloc_len_per_decode + page_size - 1);
  if (context_length > limit - extra)
    throw std::overflow_error("request-to-token capacity overflow");
  return context_length + extra;
}

} // namespace qvac_grid
