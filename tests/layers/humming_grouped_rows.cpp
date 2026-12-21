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
  {
    // An eager prefill keeps the loaded layout until its streak pays for the move.
    qvac_grid::ExpertLayoutPrefillPolicy policy(100);
    for (const bool loaded : {false, true}) {
      assert(policy.use_tensor_parallel(loaded, loaded) == loaded);
      assert(policy.use_tensor_parallel(!loaded, loaded) == loaded);
    }
    policy.add_prefill(60);
    assert(!policy.use_tensor_parallel(true, false));
    policy.add_prefill(0);
    policy.add_prefill(40);
    assert(policy.use_tensor_parallel(true, false) && !policy.use_tensor_parallel(false, true));
    // A captured step ends the streak.
    policy.end_streak();
    assert(!policy.use_tensor_parallel(true, false) && policy.use_tensor_parallel(false, true));
    policy.add_prefill(100);
    assert(policy.use_tensor_parallel(true, false));
    // Zero rows: every preference moves the experts.
    const qvac_grid::ExpertLayoutPrefillPolicy always(0);
    assert(always.use_tensor_parallel(true, false) && !always.use_tensor_parallel(false, true));
    bool rejected = false;
    try { qvac_grid::ExpertLayoutPrefillPolicy negative(-1); } catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
  }
  assert(humming_grouped_rows(31, 4, 2) == 2);
  assert(humming_grouped_rows(31, 4, 27) == 27);
  assert(humming_grouped_rows(31, 4, 0) == 0);
  assert(humming_grouped_rows(31, 4, {}) == 8);
  assert(humming_grouped_rows(32, 4, {}) == 8);
  assert(humming_grouped_rows(std::numeric_limits<std::int64_t>::max(), 1, {}) ==
         std::numeric_limits<std::int64_t>::max());
}
