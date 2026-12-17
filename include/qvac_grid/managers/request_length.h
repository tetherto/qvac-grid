#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace qvac_grid {

struct RequestTokenLimits {
  std::uint32_t max_new_tokens;
  std::uint32_t min_new_tokens;
};

// The scheduler receives the worker's logical KV capacity and max_req_len (the
// smaller of context_length - 1 and logical KV capacity - 1). Keep this bound
// consistent with PrefillAdder: the rounded prompt, output and one reserved
// page must fit *strictly* below the capacity, otherwise a queued request can
// never be admitted. HTTP context validation remains a separate earlier step.
[[nodiscard]] inline RequestTokenLimits init_req_max_new_tokens(
    std::uint32_t requested_max_new_tokens,
    std::uint32_t requested_min_new_tokens, std::int64_t input_len,
    std::int64_t max_req_len, std::int64_t max_total_num_tokens,
    std::int64_t page_size) {
  if (input_len < 0 || max_req_len <= 0 || max_total_num_tokens <= 0 ||
      page_size <= 0)
    throw std::invalid_argument("invalid scheduler request-length limits");

  // Subtract the rounding padding instead of constructing ceil_page(input_len)
  // so even an overlength input cannot overflow during page rounding.
  const std::int64_t padding =
      (page_size - input_len % page_size) % page_size;
  const std::int64_t available = max_total_num_tokens - input_len;
  const std::int64_t page_budget =
      available <= page_size || available - page_size <= padding
          ? 0
          : available - page_size - padding - 1;
  const auto max_new_tokens = static_cast<std::uint32_t>(
      std::max<std::int64_t>(
          0, std::min({static_cast<std::int64_t>(requested_max_new_tokens),
                       max_req_len - input_len - 1, page_budget})));
  return {max_new_tokens,
          std::min(requested_min_new_tokens, max_new_tokens)};
}

} // namespace qvac_grid
