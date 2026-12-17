#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include "qvac_grid/utils/json.h"

namespace qvac_grid {

// Launch facts and a borrowed model-config policy, not additional CLI knobs.
// Loading and effective-DCP resolution are lazy, in a fixed rejection order.
struct DFlashDraftRingContext {
  std::string disaggregation_mode = "null";
  std::string disaggregation_transfer_backend = "mooncake";
  double disaggregation_decode_host_receive_threshold = 1.0;
  bool enable_unified_memory = false;
  std::int64_t dcp_size = 1;
  std::function<std::int64_t(const json::Value&, std::int64_t)> draft_attention_dcp_size;
};
[[nodiscard]] std::optional<std::string> draft_kv_ring_unsupported_reason(
    const std::function<json::Value()>& load_draft_config,
    const std::optional<std::string>& draft_backend,
    const DFlashDraftRingContext& = {});

// The target's memory charge and the draft's allocation must use these same
// formulas. Counts are per DCP rank; row zero is the sink, and the last extra
// row prevents window/block aliasing.
[[nodiscard]] std::int64_t draft_kv_ring_rows_per_req(
    std::int64_t window_left, std::int64_t block_size, std::int64_t dcp_size);
[[nodiscard]] std::int64_t draft_kv_ring_pool_rows(
    std::int64_t req_to_token_rows, std::int64_t rows_per_req,
    std::int64_t page_size);

}  // namespace qvac_grid
