#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace qvac_grid {

// The number of requests a prefill pass may still admit. QVAC Grid's supported
// single-pipeline-stage path supplies max_running_requests as the pass limit;
// beam serving is rejected, so it supplies no pending members or beam width.
inline std::int64_t get_num_allocatable_reqs(
    std::int64_t pass_limit, std::int64_t running_bs,
    std::int64_t available_rows, std::int64_t num_held_rows = 0,
    std::int64_t pending_member_rows = 0,
    std::optional<std::int64_t> beam_width = std::nullopt,
    std::int64_t admitted_pending_member_rows = 0) {
  const auto row_budget = std::max<std::int64_t>(
      available_rows + num_held_rows - pending_member_rows -
          admitted_pending_member_rows,
      0);
  const auto result = std::min(pass_limit - running_bs, row_budget);
  return beam_width ? std::min(result, row_budget / *beam_width) : result;
}

// The NO_TOKEN latch after a rejection: the batch is full once a request was
// admitted or one is running.
inline bool admission_no_token_batch_is_full(std::size_t admitted,
                                             std::size_t running) {
  return admitted > 0 || running > 0;
}

}  // namespace qvac_grid
