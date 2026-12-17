#pragma once
#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace qvac_grid {
// Text-only engram history. Read the retained raw tokens before the extend
// boundary, including generated tokens on retry.
// Only the short predecessor tail is copied, even for a long cached prompt.
template <typename Result,typename Token>
inline std::vector<Result> engram_history_row_as(
    const std::vector<Token>& tokens, std::int64_t prefix_length,
    std::int64_t width) {
  if (width <= 0 || prefix_length < 0 ||
      static_cast<std::uint64_t>(prefix_length) > tokens.size())
    throw std::invalid_argument("invalid Engram predecessor extent");
  std::vector<Result> row(static_cast<std::size_t>(width), 0);
  const auto count = std::min(prefix_length, width);
  for (std::int64_t i = 0; i < count; ++i) {
    const auto token = tokens[prefix_length - count + i];
    if (token < 0 || static_cast<std::uint64_t>(token) >
        static_cast<std::uint64_t>(std::numeric_limits<Result>::max()))
      throw std::invalid_argument("Engram text token does not fit int32 history");
    row[width - count + i] = static_cast<Result>(token);
  }
  return row;
}
template<typename Token>
inline std::vector<std::int32_t> engram_history_row(const std::vector<Token>& tokens,
    std::int64_t prefix_length,std::int64_t width) {
  return engram_history_row_as<std::int32_t>(tokens,prefix_length,width);
}
template<typename Token>
inline std::vector<std::int64_t> engram_history_row_wide(const std::vector<Token>& tokens,
    std::int64_t prefix_length,std::int64_t width) {
  return engram_history_row_as<std::int64_t>(tokens,prefix_length,width);
}
}  // namespace qvac_grid
