#pragma once

#include "qvac_grid/model_executor/model_adapter.h"

#include <vector>

namespace qvac_grid {

// The GlmMoeDsaForCausalLM adapter.
[[nodiscard]] std::vector<ModelAdapterEntry> glm_moe_dsa_model_adapter_entries();

}  // namespace qvac_grid
