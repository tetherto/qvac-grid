#pragma once
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/managers/scheduler_engine.h"
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"
namespace qvac_grid {
std::vector<ModelAdapterEntry> glm5_next_model_adapter_entries();
// CUDA-free projection of the scheduler's options; kept model-owned with its
// resolved pools.
SchedulerEngine::Options glm5_next_scheduler_options(
    const ModelRuntimeContext&, const Glm5NextRuntimeConfig&);
}  // namespace qvac_grid
