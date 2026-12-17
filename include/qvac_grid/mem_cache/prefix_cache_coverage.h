#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace qvac_grid {
// Only the session allocator can establish ownership of a retained record.
// An HTTP/SSE streaming request does not imply this ownership.
enum class PrefixCacheRecordOwnership {
  kIndependentRequest,
  kBorrowedOwnStreamingRecord,
};

// Model/backend coverage required before reusing a prefix. The default keeps
// existing models' lookup behavior.
struct PrefixCacheCoverage {
  std::int64_t replay_tail_tokens = 0;

  [[nodiscard]] std::int64_t key_limit(
      std::int64_t input_tokens, std::int64_t maximum_prefix,
      PrefixCacheRecordOwnership ownership =
          PrefixCacheRecordOwnership::kIndependentRequest) const {
    if (input_tokens < 0 || replay_tail_tokens < 0)
      throw std::invalid_argument("invalid prefix-cache coverage extent");
    const auto tail = ownership == PrefixCacheRecordOwnership::kBorrowedOwnStreamingRecord
                          ? 0 : replay_tail_tokens;
    return std::clamp(maximum_prefix, std::int64_t{0},
                      std::max(std::int64_t{0}, input_tokens - tail));
  }
};
}  // namespace qvac_grid
