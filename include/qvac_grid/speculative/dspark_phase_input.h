#pragma once
#include "qvac_grid/layers/attention/attention_backend.h"

#include <cstdint>

namespace qvac_grid {
// A DSpark draft or verify window's uniform per-request width (the verify
// input's draft_token_num or the draft's query_token_num), set before
// attention-DP synchronization scales and pads the window.
struct DSparkPhaseInput : AttentionSpecInput {
  DSparkPhaseInput() = default;
  explicit DSparkPhaseInput(std::int64_t w) : width(w) {}
  std::int64_t width{};
  std::int64_t num_tokens_per_req() const noexcept override { return width; }
};
}  // namespace qvac_grid
