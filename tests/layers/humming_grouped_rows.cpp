#include "qvac_grid/layers/moe/humming_grouped_rows.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <limits>

int main() {
  using qvac_grid::humming_grouped_rows;
  assert(humming_grouped_rows(31, 4, 2) == 2);
  assert(humming_grouped_rows(31, 4, 27) == 27);
  assert(humming_grouped_rows(31, 4, 0) == 0);
  assert(humming_grouped_rows(31, 4, {}) == 8);
  assert(humming_grouped_rows(32, 4, {}) == 8);
  assert(humming_grouped_rows(std::numeric_limits<std::int64_t>::max(), 1, {}) ==
         std::numeric_limits<std::int64_t>::max());
}
