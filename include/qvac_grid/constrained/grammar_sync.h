#pragma once
#include "qvac_grid/constrained/grammar_manager.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

namespace qvac_grid {
// Scheduler-thread host collective over the rank control/acknowledgement
// sockets, between step ingestion and model execution. The consensus checker
// keeps its separate sockets and background thread.
GrammarSync make_grammar_sync(int rank, int world_size,
    scheduler_ipc::Socket* gather, std::vector<scheduler_ipc::Socket*> replies,
    std::chrono::milliseconds timeout);
} // namespace qvac_grid
