#pragma once

#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace qvac_grid::layer_boundary {
// Row placement only; hidden dimensions, padding and row order remain
// properties of the forward, not the tensor.
enum class TokenAxis : std::uint8_t { ATTN_DP = 1, ATTN_CP = 2, ATTN_TP = 4 };
enum class SumGroup { ATTN_TP, ATTN_CP, TP, MOE_OUTPUT };
struct Layout {
  std::uint8_t sharded = 0;
  static Layout sharded_over(std::initializer_list<TokenAxis> axes,
                            std::int64_t dp, std::int64_t cp, std::int64_t tp) {
    Layout result;
    for (const auto axis : axes) {
      const auto size = axis == TokenAxis::ATTN_DP ? dp : axis == TokenAxis::ATTN_CP ? cp : tp;
      if (size > 1) result.sharded |= static_cast<std::uint8_t>(axis);
    }
    return result;
  }
  bool operator==(const Layout&) const = default;
};
enum class RowMove { GATHER_ATTN_TP, GATHER_ATTN_DP, SCATTER_ATTN_DP, SLICE_ATTN_TP };
// Row moves, resolved from immutable stage layouts. Invalid moves are rejected
// before any communication, including a mixed gather/cut.
inline std::vector<RowMove> row_moves(Layout rows, Layout to) {
  const auto gathered = rows.sharded & ~to.sharded;
  const auto cut = to.sharded & ~rows.sharded;
  if ((gathered && cut) || ((gathered | cut) & static_cast<int>(TokenAxis::ATTN_CP)))
    throw std::invalid_argument("layer boundary does not support these row layouts");
  std::vector<RowMove> moves;
  if (gathered & static_cast<int>(TokenAxis::ATTN_TP)) moves.push_back(RowMove::GATHER_ATTN_TP);
  if (gathered & static_cast<int>(TokenAxis::ATTN_DP)) moves.push_back(RowMove::GATHER_ATTN_DP);
  if (cut & static_cast<int>(TokenAxis::ATTN_DP)) moves.push_back(RowMove::SCATTER_ATTN_DP);
  if (cut & static_cast<int>(TokenAxis::ATTN_TP)) moves.push_back(RowMove::SLICE_ATTN_TP);
  return moves;
}
}  // namespace qvac_grid::layer_boundary
