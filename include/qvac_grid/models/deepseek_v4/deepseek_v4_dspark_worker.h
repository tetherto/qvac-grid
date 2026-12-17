#pragma once
#include "qvac_grid/models/deepseek_v4/deepseek_v4_tp_model_worker.h"

namespace qvac_grid {
// DSparkWorkerV2: the shared DSparkWorker over the V4 target and its loaded
// draft, with V4's window metadata, head and pool hooks.
std::unique_ptr<TpModelWorker> make_deepseek_v4_dspark_worker(
    std::unique_ptr<DeepseekV4TpModelWorker> target);
}
