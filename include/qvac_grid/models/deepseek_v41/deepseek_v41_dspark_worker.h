#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_tp_model_worker.h"
#include "qvac_grid/speculative/dspark_worker.h"
namespace qvac_grid {
// Model-owned metadata/head/cache hooks for the shared DSparkWorker.
std::unique_ptr<TpModelWorker> make_deepseek_v41_dspark_worker(
    std::unique_ptr<DeepseekV41TpModelWorker> target,
    std::optional<DSparkAdaptiveConfig> adaptive = std::nullopt);
}
