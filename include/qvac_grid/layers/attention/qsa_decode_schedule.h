#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

namespace qvac_grid {
// The kernel strides by this compile-time value, so its grid must use the
// same value.
inline constexpr std::array<int, 3> qsa_decode_cta_levels{1, 16, 256};
inline int qsa_decode_ctas_per_row(std::int64_t rows, int sms) {
  if (rows <= 0 || sms <= 0)
    throw std::invalid_argument("QSA decode requires positive rows and SM count");
  const auto wanted = (4 * std::int64_t{sms} + rows - 1) / rows;
  for (const int level : qsa_decode_cta_levels)
    if (level >= wanted) return level;
  return qsa_decode_cta_levels.back();
}
}  // namespace qvac_grid
