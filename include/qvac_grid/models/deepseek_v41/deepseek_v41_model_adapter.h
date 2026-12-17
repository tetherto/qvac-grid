#pragma once

#include <vector>

#include "qvac_grid/model_executor/model_adapter.h"

namespace qvac_grid {

// DeepSeek V4's architectures.
[[nodiscard]] std::vector<ModelAdapterEntry> deepseek_v41_model_adapter_entries();

}  // namespace qvac_grid
