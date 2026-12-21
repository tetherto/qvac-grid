#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/speculative/spec_info.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_rank_worker.h"

#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_worker.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_tp_model_worker.h"
#include "qvac_grid/observability/memory_trace.h"

#include <ATen/Parallel.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
std::unique_ptr<TpModelWorker> make_deepseek_v41_rank_worker(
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
  const bool dspark = model.speculative_algorithm == "dspark";
  if (!dspark && ((!model.speculative_algorithm.empty() &&
                   model.speculative_algorithm != "none") ||
                  model.speculative_num_draft_tokens))
    throw std::invalid_argument(
        "V4.1 supports only DSPARK speculative decoding");
  DeepseekV41TpModelWorker::Config worker_config;
  worker_config.checkpoint = model.model_path;
  worker_config.manifest = model.manifest;
  worker_config.rank = rank;
  worker_config.world_size = world_size;
  worker_config.device = device;
  worker_config.engram = EngramConfig::from_json(model.engram_config);
  worker_config.attn_dp_size = static_cast<std::int64_t>(model.attn_dp_size);
  worker_config.ep_size = static_cast<std::int64_t>(model.ep_size);
  worker_config.fused_indexer_prefill = model.enable_fused_indexer_prefill;
  worker_config.enable_dp_lm_head = model.enable_dp_lm_head;
  worker_config.fused_moe_finalize = model.enable_tbo_fused_moe_finalize;
  worker_config.moe_layout_prefill_switch_tokens = model.moe_layout_prefill_switch_tokens;
  if (model.enable_two_batch_overlap)
    worker_config.tbo_threshold = model.tbo_token_distribution_threshold;
  // Resolved by the adapter (validate_deepseek_v41_features); unresolved
  // callers keep the TP-only default.
  worker_config.decoder_swa_bounded_replay =
      model.enable_decoder_swa_bounded_replay.value_or(true);
  worker_config.context = model.context_length;
  worker_config.max_total_tokens = model.max_total_tokens;
  worker_config.max_requests = model.max_running_requests;
  worker_config.chunked_prefill_size = model.chunked_prefill_size;
  worker_config.disable_radix_cache = model.disable_radix_cache;
  worker_config.disable_overlap_schedule = model.disable_overlap_schedule;
  worker_config.disable_custom_all_reduce = model.disable_custom_all_reduce;
  worker_config.moe_runner_backend = model.moe_runner_backend;
  worker_config.speculative_moe_runner_backend = model.speculative_moe_runner_backend;
  worker_config.enable_torch_symm_mem = model.enable_torch_symm_mem;
  worker_config.enforce_disable_flashinfer_allreduce_fusion =
      model.enforce_disable_flashinfer_allreduce_fusion;
  worker_config.mem_fraction_static = schedule.mem_fraction_static;
  worker_config.swa_full_tokens_ratio = model.swa_full_tokens_ratio;
  worker_config.random_seed = random_seed;
  worker_config.sampling_backend = sampling_backend;
  worker_config.rendezvous = std::move(rendezvous);
  worker_config.cuda_graph = !decode_cuda_graph_disabled(schedule);
  worker_config.dspark = dspark;
  worker_config.language_model_only = model.language_model_only;
  worker_config.mm_attention_backend = model.mm_attention_backend;
  worker_config.speculative_num_draft_tokens =
      max_speculative_num_draft_tokens(model.speculative_adaptive,
          model.speculative_adaptive_config,model.speculative_num_draft_tokens);
  worker_config.cuda_graph_batch_sizes = model.cuda_graph_batch_sizes;
  worker_config.prefill_cuda_graph_bs = prefill_cuda_graph_bs(model, true);
  auto target =
      std::make_unique<DeepseekV41TpModelWorker>(std::move(worker_config));
  auto worker = create_worker(
      model, std::move(target), {},
      [&model](std::unique_ptr<TpModelWorker> target) {
        std::optional<DSparkAdaptiveConfig> adaptive;
        if(model.speculative_adaptive)
          adaptive=DSparkAdaptiveConfig{model.speculative_adaptive_config,
              model.speculative_num_draft_tokens-1,std::nullopt};
        return make_deepseek_v41_dspark_worker(
            std::unique_ptr<DeepseekV41TpModelWorker>(
                static_cast<DeepseekV41TpModelWorker *>(target.release())),std::move(adaptive));
      });
  memory_trace_phase(device, "speculative_worker");
  memory_trace_blocks(device, "speculative_worker");
  memory_trace_reset_peaks(device);
  return worker;
}

} // namespace qvac_grid
