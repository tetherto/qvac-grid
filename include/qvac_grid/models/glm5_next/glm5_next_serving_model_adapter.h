#pragma once
#include "qvac_grid/model_executor/serving_model_adapter.h"

namespace qvac_grid {
[[nodiscard]] std::unique_ptr<ServingModelAdapter> make_glm5_next_serving_adapter();
}
