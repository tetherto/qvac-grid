#pragma once

#include <algorithm>
#include <cstdint>
#include <span>

namespace qvac_grid {
// Eager prefill sees scheduler counts shared by every expert owner.
// Captured graphs use only the row geometry fixed at capture time.
inline bool use_tensor_parallel_experts(std::int64_t rows, std::int64_t tp_limit,
                                        std::span<const std::int64_t> eager_prefill_rows = {}) {
  return rows <= tp_limit ||
         std::count_if(eager_prefill_rows.begin(), eager_prefill_rows.end(),
                       [](std::int64_t count) { return count > 0; }) == 1;
}
}  // namespace qvac_grid
