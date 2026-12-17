#pragma once

#include <optional>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/model_adapter.h"

namespace qvac_grid {

// DeepSeek V4's architectures: the target and the DSpark draft.
[[nodiscard]] std::vector<ModelAdapterEntry> deepseek_v4_model_adapter_entries();

// For the bundled V4/V4.1 drafts (DeepseekV4ForCausalLMDSpark: compressed KV,
// MoE), DSpark with attention DP needs attention TP 1.
[[nodiscard]] std::optional<std::string> deepseek_v4_dspark_draft_dp_rejection(
    const ServerArgs& args);

}  // namespace qvac_grid
