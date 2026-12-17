#pragma once

#include "qvac_grid/utils/json.h"

namespace qvac_grid {

// Model-owned translation of the DeepSeek V4.1 config. Normalization preserves
// explicit nulls and outer-config precedence. It is separate from construction
// defaults.
json::Value normalize_deepseek_v41_config(const json::Value& config);
json::Value deepseek_v41_config_defaults(const json::Value& normalized);
// --language-model-only, or the checkpoint's language_model_only.
bool deepseek_v41_language_model_only(const json::Value& config, bool flag);

}  // namespace qvac_grid
