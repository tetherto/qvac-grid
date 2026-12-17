#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_rank_worker.h"

#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_dspark_worker.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_tp_model_worker.h"

#include <ATen/Parallel.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
std::unique_ptr<TpModelWorker> make_deepseek_v4_rank_worker(
    const SchedulerProcessArguments &process,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous) {
  const ServerArgs &model = process.server_args;
  const int device = process.device;
  const int rank = process.rank;
  const int world_size = process.world_size;
  const std::uint64_t random_seed = process.random_seed;
  const SamplingBackend sampling_backend = process.sampling_backend;
  const ScheduleArguments &schedule = process.schedule;

  // DeepSeek's checkpoint transforms are large CPU tensor operations.
  // Apply the old rank-main limits at the model-construction boundary:
  // scheduler-process setup runs first and may initialize a parallel
  // runtime before this factory is entered.
  at::set_num_threads(1);
  at::set_num_interop_threads(1);
  const DeepseekV4ModelConfig checkpoint =
      DeepseekV4ModelConfig::from_model_directory(model.model_path);
  if ((model.speculative_algorithm == "dspark") &&
      model.speculative_num_draft_tokens != checkpoint.dspark_block_size) {
    if (rank == 0) {
      std::cerr << "DeepSeek DSpark: checkpoint pins dspark_block_size="
                << checkpoint.dspark_block_size
                << "; ignoring --speculative-num-draft-tokens="
                << model.speculative_num_draft_tokens << '\n';
    }
  }
  DeepseekV4TpModelWorker::Config worker_config;
  worker_config.model_directory = model.model_path;
  worker_config.moe_runner_backend = model.moe_runner_backend;
  worker_config.manifest = model.manifest;
  worker_config.artifacts = model.manifest.parent_path();
  worker_config.rank = rank;
  worker_config.world_size = world_size;
  worker_config.device = device;
  worker_config.max_running_requests =
      static_cast<std::int64_t>(model.max_running_requests);
  worker_config.max_sequence_length = model.context_length;
  worker_config.max_total_tokens = model.max_total_tokens;
  worker_config.chunked_prefill_size = model.chunked_prefill_size;
  worker_config.disable_custom_all_reduce = model.disable_custom_all_reduce;
  worker_config.enable_torch_symm_mem = model.enable_torch_symm_mem;
  worker_config.speculative_num_draft_tokens =
      static_cast<std::int64_t>(model.speculative_num_draft_tokens);
  worker_config.mem_fraction_static = schedule.mem_fraction_static;
  worker_config.swa_full_tokens_ratio = model.swa_full_tokens_ratio;
  worker_config.radix_cache = !model.disable_radix_cache;
  worker_config.disable_overlap_schedule = model.disable_overlap_schedule;
  worker_config.random_seed = random_seed;
  worker_config.sampling_backend = sampling_backend;
  worker_config.rendezvous = std::move(rendezvous);
  worker_config.dspark = (model.speculative_algorithm == "dspark");
  worker_config.attn_dp_size = static_cast<std::int64_t>(model.attn_dp_size);
  worker_config.enable_dp_lm_head = model.enable_dp_lm_head;
  worker_config.cuda_graph = !decode_cuda_graph_disabled(schedule);
  // The resolved cuda_graph_config[decode].bs; the worker clamps it to the
  // request pool once the pools are sized.
  worker_config.prefill_cuda_graph_bs = prefill_cuda_graph_bs(model, true);
  if (worker_config.cuda_graph)
    worker_config.graph_batch_sizes =
        parse_cuda_graph_batch_sizes(model.cuda_graph_batch_sizes);
  auto target =
      std::make_unique<DeepseekV4TpModelWorker>(std::move(worker_config));
  return create_worker(
      model, std::move(target), {},
      [](std::unique_ptr<TpModelWorker> target) {
        return make_deepseek_v4_dspark_worker(
            std::unique_ptr<DeepseekV4TpModelWorker>(
                static_cast<DeepseekV4TpModelWorker *>(target.release())));
      });
}

} // namespace qvac_grid
