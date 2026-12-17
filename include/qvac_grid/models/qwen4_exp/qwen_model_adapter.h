#pragma once

#include <vector>

#include "qvac_grid/model_executor/model_adapter.h"

namespace qvac_grid {

// Validate the resolved EAGLE/NEXTN flags. Return draft steps excluding the
// root, as the model's internal step API expects.
[[nodiscard]] std::uint32_t qwen_speculative_steps(
    const ModelRuntimeContext& context, std::int64_t indexer_compress_ratio);

// Qwen4Exp's architectures.
[[nodiscard]] std::vector<ModelAdapterEntry> qwen_model_adapter_entries();

}  // namespace qvac_grid
