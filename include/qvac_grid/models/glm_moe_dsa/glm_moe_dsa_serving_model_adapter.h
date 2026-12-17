#pragma once

#include "qvac_grid/model_executor/serving_model_adapter.h"

#include <memory>

namespace qvac_grid {

// GlmMoeDsaForCausalLM serving: the checkpoint's chat template, and the glm45
// reasoning parser only when --reasoning-parser selects it.
[[nodiscard]] std::unique_ptr<ServingModelAdapter> make_glm_moe_dsa_serving_adapter();

}  // namespace qvac_grid
