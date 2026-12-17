#include "qvac_grid/models/qwen3_5/qwen3_5_rank_worker.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/speculative/spec_info.h"

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_tp_model_worker.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
std::unique_ptr<TpModelWorker> make_qwen3_5_rank_worker(
    const SchedulerProcessArguments &process,
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous) {
  const ServerArgs &args = process.server_args;
  HybridRuntimeOptions options;
  options.linear_attention = {
      args.linear_attn_backend, args.linear_attn_decode_backend,
      args.linear_attn_prefill_backend, args.linear_attn_verify_backend};
  options.attention_backend = args.attention_backend;
  options.prefill_attention_backend = args.prefill_attention_backend;
  options.decode_attention_backend = args.decode_attention_backend;
  options.context_length = args.context_length;
  options.max_total_tokens = args.max_total_tokens;
  options.multimodal = args.is_multimodal;
  options.max_running_requests = args.max_running_requests;
  options.chunked_prefill_size =
      std::max<std::int64_t>(0, args.chunked_prefill_size);
  options.mamba_cache_size = args.max_mamba_cache_size;
  options.disable_radix_cache = args.disable_radix_cache;
  options.mamba_track_interval = args.mamba_track_interval;
  options.mamba_radix_cache_strategy = args.mamba_radix_cache_strategy;
  options.prefill_graph_buckets = args.prefill_cuda_graph_bs;
  options.decode_graphs = !decode_cuda_graph_disabled(args);
  options.decode_graph_max_bs = args.cuda_graph_max_bs;
  options.decode_graph_batch_sizes = args.cuda_graph_batch_sizes;
  options.mamba_full_memory_ratio = args.mamba_full_memory_ratio;
  options.speculative_num_steps = args.speculative_num_steps;
  options.speculative_eagle_topk = args.speculative_eagle_topk;
  options.speculative_num_draft_tokens = args.speculative_num_draft_tokens;
  options.speculative_adaptive = args.speculative_adaptive;
  options.speculative_adaptive_config = args.speculative_adaptive_config;
  options.speculative_adaptive_policy = args.speculative_adaptive_policy;
  options.speculative_max_num_draft_tokens = max_speculative_num_draft_tokens(
      args.speculative_adaptive, args.speculative_adaptive_config, args.speculative_num_draft_tokens);
  const int device = process.device;
  const int rank = process.rank;
  const std::uint64_t random_seed = process.random_seed;
  const SamplingBackend sampling_backend = process.sampling_backend;
  const ScheduleArguments &schedule = process.schedule;

  auto context = make_runtime_context(args);
  context.parallel.tp_rank = rank;
  context.parallel.local_devices = {device};
  context.parallel.validate_worker();
  options.device = device;
  options.overlap_schedule = !schedule.disable_overlap_schedule;
  options.enable_mamba_extra_buffer =
      resolved_mamba_cache_strategy(args.mamba_radix_cache_strategy,
                                    args.mamba_scheduler_strategy,
                                    args.disable_radix_cache) != MambaCacheStrategy::NoBuffer;
  options.random_seed = random_seed;
  options.sampling_backend = sampling_backend;
  options.mem_fraction_static = schedule.mem_fraction_static;
  options.max_prefill_tokens = schedule.max_prefill_tokens;
  options.enable_priority_scheduling = schedule.enable_priority_scheduling;
  options.schedule_low_priority_values_first =
      schedule.schedule_low_priority_values_first;
  options.schedule_conservativeness = schedule.schedule_conservativeness;
  // The kernel package the engine located (QVAC_GRID_KERNEL_MANIFEST).
  const char *manifest = std::getenv("QVAC_GRID_KERNEL_MANIFEST");
  if (manifest == nullptr || *manifest == '\0')
    throw std::invalid_argument(
        "QVAC_GRID_KERNEL_MANIFEST names no kernel package");
  const std::filesystem::path manifest_path(manifest);
  auto package = std::make_shared<AotKernelPackage>(
      KernelManifest::from_file(manifest_path), manifest_path.parent_path());
  // An external DFLASH draft defers the target's pools, backends and graphs
  // until the shared worker has built the draft.
  const bool dflash = args.speculative_algorithm == "DFLASH";
  TpModelWorkerStartup startup;
  if (dflash)
    startup = dflash_target_worker_startup(args,
        Qwen3_5TextConfig::from_model_directory(args.model_path).num_hidden_layers);
  auto worker = std::make_unique<Qwen3_5TpModelWorker>(
      context, std::move(package), options, std::move(rendezvous), std::move(startup));
  if (dflash) {
    const auto* target = worker.get();
    const DFlashTargetResources resources{&target->kernels(), &target->package(),
        [target] { return target->options().decode_graph_buckets; }};
    // Qwen3.5 pools use one-token pages unless --page-size sets them, as
    // mamba_radix_cache_model resolves for the scheduler.
    auto resolved = args;
    if (resolved.page_size <= 0) resolved.page_size = 1;
    return create_worker(resolved, std::move(worker), nullptr, {}, &resources);
  }
  auto draft = worker->take_draft_worker();
  return create_worker(args, std::move(worker), std::move(draft));
}

} // namespace qvac_grid
