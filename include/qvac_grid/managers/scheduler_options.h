#pragma once

#include "qvac_grid/managers/scheduler_engine.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/managers/scheduler_loop.h"

namespace qvac_grid {

// One projection of frontend options, then one rank-local resolution of the
// hardware defaults. Model adapters may supply checkpoint/backend metadata;
// they do not rebuild scheduling policy or transport it through the
// environment.
[[nodiscard]] SchedulerEngine::Options
make_scheduler_engine_options(const ModelRuntimeContext &context,
                              std::string architecture);
void resolve_rank_scheduler_args(ServerArgs &args, double gpu_memory_mib);
// The serving context's arguments as each rank resolves them; models size
// memory with this before their rank processes start.
[[nodiscard]] ServerArgs resolved_rank_server_args(
    const ModelRuntimeContext &context, double gpu_memory_mib);
// reserve_for_graph_mb's decode width: zero when the decode phase is disabled.
[[nodiscard]] inline std::int64_t decode_cuda_graph_reserve_bs(const ServerArgs &args) {
  return decode_cuda_graph_disabled(args) ? 0 : args.cuda_graph_max_bs;
}
// Prefill-graph sizes from the resolved rank arguments: empty when the
// prefill phase is disabled. use_mla is the model's attention arch (MLA caps
// the default at 8192 tokens).
[[nodiscard]] std::vector<std::int64_t> prefill_cuda_graph_bs(
    const ServerArgs &args, bool use_mla);
[[nodiscard]] SchedulerLoopConfig
make_scheduler_loop_config(const SchedulerProcessArguments &process);

} // namespace qvac_grid
