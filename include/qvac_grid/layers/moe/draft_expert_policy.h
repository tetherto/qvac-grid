#pragma once
#include <string_view>

namespace qvac_grid {
// An adaptive target can keep its proposal network on the checkpoint's
// tensor partition and original activation precision. Explicit draft
// backends retain their own requested execution policy.
inline bool use_tensor_parallel_humming_draft(std::string_view target,
                                               std::string_view draft) {
  return target == "humming_adaptive" && draft.empty();
}
}  // namespace qvac_grid
