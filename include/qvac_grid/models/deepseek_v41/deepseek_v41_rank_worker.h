#pragma once
#include "qvac_grid/model_executor/model_adapter.h"

namespace qvac_grid {
std::unique_ptr<TpModelWorker> make_deepseek_v41_rank_worker(
    const SchedulerProcessArguments& process,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous);
}  // namespace qvac_grid
