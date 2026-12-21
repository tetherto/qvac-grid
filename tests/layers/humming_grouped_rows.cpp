#include "qvac_grid/layers/moe/adaptive_expert_layout.h"
#include <array>
#include "qvac_grid/layers/moe/humming_grouped_rows.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <limits>

int main() {
  using qvac_grid::humming_grouped_rows;
  using qvac_grid::use_tensor_parallel_experts;
  assert(use_tensor_parallel_experts(8, 8));
  assert(!use_tensor_parallel_experts(9, 8));
  assert(use_tensor_parallel_experts(32, 8, std::array<std::int64_t, 3>{0, 32, 0}));
  assert(!use_tensor_parallel_experts(32, 8, std::array<std::int64_t, 3>{16, 0, 16}));
  assert(humming_grouped_rows(31, 4, 2) == 2);
  assert(humming_grouped_rows(31, 4, 27) == 27);
  assert(humming_grouped_rows(31, 4, 0) == 0);
  assert(humming_grouped_rows(31, 4, {}) == 8);
  assert(humming_grouped_rows(32, 4, {}) == 8);
  assert(humming_grouped_rows(std::numeric_limits<std::int64_t>::max(), 1, {}) ==
         std::numeric_limits<std::int64_t>::max());
}
