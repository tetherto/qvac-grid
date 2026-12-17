#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/mem_cache/allocation_sizing.h"

#include <algorithm>
#include <cctype>
#include <utility>

namespace qvac_grid {
SchedulerEngine::Options
make_scheduler_engine_options(const ModelRuntimeContext &context,
                              std::string architecture) {
  SchedulerEngine::Options result;
  result.model_directory = context.model_directory;
  result.architecture = std::move(architecture);
  result.parallel_config = context.parallel;
  auto &args = result.server_args;
  if (context.server_args)
    args = *context.server_args;
  // Direct C++ callers use the same typed projection as the CLI frontend.
  static_cast<RuntimeBackendArgs &>(args) = context.backend;
  args.model_path = context.model_directory;
  args.artifact_directory = context.artifact_directory;
  args.tp_size = context.parallel.tp_size;
  args.ep_size = context.parallel.ep_size;
  args.dp_size = context.parallel.dp_size;
  args.pp_size = context.parallel.pp_size;
  args.cp_size = context.parallel.cp_size;
  args.context_length = context.max_sequence_length;
  args.max_total_tokens = context.max_total_tokens;
  args.max_running_requests = context.max_running_requests;
  args.requested_max_running_requests = context.requested_max_running_requests;
  args.max_running_requests_explicit =
      context.requested_max_running_requests.has_value();
  args.max_prefill_tokens =
      context.max_prefill_tokens > 0 ? context.max_prefill_tokens : 16384;
  args.chunked_prefill_size = context.chunked_prefill_size;
  args.disable_radix_cache = !context.enable_radix_cache;
  args.disable_cuda_graph = context.disable_cuda_graph;
  args.disable_decode_cuda_graph = context.disable_decode_cuda_graph;
  args.disable_prefill_cuda_graph = context.disable_prefill_cuda_graph;
  args.cuda_graph_batch_sizes = context.cuda_graph_batch_sizes;
  args.disable_custom_all_reduce = context.disable_custom_all_reduce;
  args.enable_torch_symm_mem = context.enable_torch_symm_mem;
  args.speculative_algorithm = context.speculative_algorithm;
  args.speculative_num_steps = context.speculative_num_steps;
  args.speculative_eagle_topk = context.speculative_eagle_topk;
  args.speculative_num_draft_tokens = context.speculative_num_draft_tokens;
  args.speculative_adaptive = context.speculative_adaptive;
  args.speculative_adaptive_config = context.speculative_adaptive_config;
  args.speculative_adaptive_policy = context.speculative_adaptive_policy;
  auto schedule = context.schedule;
  schedule.max_prefill_tokens = args.max_prefill_tokens;
  schedule.enable_priority_scheduling = context.enable_priority_scheduling;
  schedule.disable_priority_preemption = context.disable_priority_preemption;
  schedule.schedule_low_priority_values_first =
      context.schedule_low_priority_values_first;
  schedule.prefill_decode_interval = context.prefill_decode_interval;
  schedule.priority_scheduling_preemption_threshold =
      context.priority_scheduling_preemption_threshold;
  schedule.enable_mixed_chunk = context.enable_mixed_chunk;
  schedule.schedule_conservativeness = context.schedule_conservativeness;
  schedule.disable_cuda_graph = context.disable_cuda_graph;
  schedule.disable_decode_cuda_graph = context.disable_decode_cuda_graph;
  schedule.disable_prefill_cuda_graph = context.disable_prefill_cuda_graph;
  schedule.mem_fraction_static = context.memory_fraction_static;
  schedule.reasoning_parser = context.reasoning_parser;
  schedule.watchdog_timeout = context.watchdog_timeout;
  apply_schedule_arguments(args, schedule);
  result.schedule = schedule_arguments(args);
  result.deterministic_inference = args.enable_deterministic_inference;
  result.random_seed = args.random_seed;
  result.sampling_backend = args.sampling_backend;
  result.radix_cache = !args.disable_radix_cache;
  result.initial_result.request_pool_capacity = args.max_running_requests;
  result.initial_result.mamba_state_capacity = args.max_mamba_cache_size;
  // Kernel compilation and graph capture may exceed the transport's default.
  result.startup_timeout = std::chrono::hours(1);
  return result;
}

void resolve_rank_scheduler_args(ServerArgs &args, double gpu_memory_mib) {
  const auto tier = gpu_memory_tier(gpu_memory_mib, args.tp_size);
  if (args.chunked_prefill_size == 0) {
    args.chunked_prefill_size = tier.chunked_prefill_size;
    // handle_data_parallelism runs after memory_hook's tier choice.
    split_chunked_prefill_size(args);
  }
  // memory_hook decode-graph section, resolved once per rank whatever the
  // phase backend: memory sizing reads max_bs (decode_cuda_graph_reserve_bs)
  // and capture clamps bs to the final request pool
  // (get_batch_sizes_to_capture).
  if (args.cuda_graph_max_bs != 0) return;
  std::optional<std::int64_t> requested;
  if (args.requested_max_running_requests)
    requested = static_cast<std::int64_t>(*args.requested_max_running_requests);
  const auto decode = resolve_decode_cuda_graph_config({
      .tier_max_bs = tier.decode_graph_max_bs,
      .max_running_requests = requested,
      .bs = parse_cuda_graph_batch_sizes(args.cuda_graph_batch_sizes),
      .speculative = speculative_decoding_enabled(args),
      .disable_padding = args.disable_cuda_graph_padding});
  args.cuda_graph_max_bs = decode.max_bs;
  args.cuda_graph_batch_sizes = format_cuda_graph_batch_sizes(decode.bs);
}

ServerArgs resolved_rank_server_args(const ModelRuntimeContext &context,
                                     double gpu_memory_mib) {
  auto args = make_scheduler_engine_options(context, {}).server_args;
  resolve_rank_scheduler_args(args, gpu_memory_mib);
  return args;
}

std::vector<std::int64_t> prefill_cuda_graph_bs(const ServerArgs &args,
                                                bool use_mla) {
  if (prefill_cuda_graph_disabled(args)) return {};
  if (!args.cuda_graph_bs_prefill.empty()) {
    auto sizes = args.cuda_graph_bs_prefill;
    // Capture builds dummy inputs without eager padding. Match the gathered
    // attention-TP shards and the two-batch split before deduplicating.
    const ParallelTopology topology(args.tp_size, args.attn_dp_size, args.ep_size);
    const auto shard_width = topology.attn_dp_size() > 1 ? topology.attn_tp_size() : 1;
    const auto alignment = shard_width * (args.enable_two_batch_overlap ? 2 : 1);
    for (auto& size : sizes)
      size = aligned_cuda_graph_request_capacity(size, alignment);
    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
  }
  std::optional<std::int64_t> max_bs, max_total_tokens;
  if (args.cuda_graph_max_bs_prefill > 0) max_bs = args.cuda_graph_max_bs_prefill;
  if (args.max_total_tokens_explicit && args.max_total_tokens > 0)
    max_total_tokens = static_cast<std::int64_t>(args.max_total_tokens);
  return resolve_prefill_cuda_graph_bs(max_bs, args.chunked_prefill_size,
                                       use_mla, max_total_tokens);
}

SchedulerLoopConfig
make_scheduler_loop_config(const SchedulerProcessArguments &process) {
  const auto &args = process.server_args;
  SchedulerLoopConfig result;
  result.model_directory = args.model_path;
  result.device = process.device;
  result.max_sequence_length = args.context_length;
  result.enable_radix_cache = !args.disable_radix_cache;
  result.hicache = static_cast<const HiCacheArguments&>(args);
  // served_model_name defaults to model_path.
  result.served_model_name =
      args.served_model_name.empty() ? args.model_path.string() : args.served_model_name;
  result.file_storage_path = args.file_storage_path;
  result.enable_metrics = args.enable_metrics;
  result.mamba_track_interval = args.mamba_track_interval;
  result.hybrid_cache_checkpoints_level = args.hybrid_cache_checkpoints_level;
  // The DFLASH family prepares a verify step through
  // DFlashDraftInputV2.prepare_for_decode, whose add_spec_decode_headroom_pages
  // takes the spec-decode headroom (default 2 pages, none under HiSparse, which
  // is not offered); EAGLE's verify preparation takes none.
  result.spec_decode_headroom_pages =
      speculative_dflash_family(args)
          ? spec_decode_headroom_pages(kSpecDecodeHeadroomPagesDefault, /*hisparse=*/false)
          : 0;
  result.chunked_prefill_size = args.chunked_prefill_size;
  result.deterministic_inference = args.enable_deterministic_inference;
  if (speculative_decoding_enabled(args)) {
    result.speculative_algorithm = args.speculative_algorithm;
    std::transform(result.speculative_algorithm.begin(), result.speculative_algorithm.end(),
                   result.speculative_algorithm.begin(),
                   [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    // NEXTN is an alias of EAGLE.
    if (result.speculative_algorithm == "NEXTN") result.speculative_algorithm = "EAGLE";
  }
  result.random_seed = process.random_seed;
  result.schedule = schedule_arguments(args);
  result.tp_rank = process.rank;
  result.tp_size = process.world_size;
  return result;
}
} // namespace qvac_grid
