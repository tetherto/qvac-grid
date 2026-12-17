#include "qvac_grid/models/glm5_next/glm5_next_model.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/models/glm5_next/glm5_next_tp_model_worker.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/distributed/parallel_state.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/mem_cache/hicache_attachment.h"
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <iostream>
#include "dp_scheduler.h"

using namespace qvac_grid;
namespace {
// A CPU-future counter exercises the graph's fallback barrier:
// captured state accessors cannot wait again when the executable is replayed.
struct LoadWait : CacheEvent {
  int waits = 0;
  void record() override {}
  void wait() override { ++waits; }
  void synchronize() override {}
  bool query() override { return true; }
};
}
int main(int argc, char** argv) {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_MARLIN_MANIFEST");
    const auto* model = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    const auto* rank_text = std::getenv("QVAC_GRID_TP_RANK");
    const auto* world_text = std::getenv("QVAC_GRID_TP_WORLD_SIZE");
    if (!manifest || !model || !rank_text || !world_text) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: GLM checkpoint, manifest and process-rank group required\n";
      return 77;
    }
    const auto rank = std::stoi(rank_text), world = std::stoi(world_text);
    const at::Device device(at::kCUDA, rank);
    const c10::cuda::CUDAGuard guard(device);
    const auto config = Glm5NextConfig::from_model_directory(model);
    const bool dp_load = argc > 1 && std::string_view(argv[1]) == "--dp-load";
    const bool dp_scheduler_prefill = argc > 1 &&
        std::string_view(argv[1]) == "--dp-scheduler-prefill-graphs";
    const bool dp_scheduler_graphs = dp_scheduler_prefill ||
        (argc > 1 && std::string_view(argv[1]) == "--dp-scheduler-graphs");
    const bool dp_prefill_graphs = argc > 1 && std::string_view(argv[1]) == "--dp-prefill-graphs";
    const bool dp_graphs = dp_prefill_graphs || dp_scheduler_graphs ||
        (argc > 1 && std::string_view(argv[1]) == "--dp-graphs");
    const bool dp_forward = (!dp_scheduler_graphs && dp_graphs) || (argc > 1 && std::string_view(argv[1]) == "--dp-forward");
    const bool dp_scheduler = dp_scheduler_graphs || (argc > 1 && std::string_view(argv[1]) == "--dp-scheduler");
    const auto dp_size = (dp_load || dp_forward || dp_scheduler) && argc > 2 ? std::stoll(argv[2]) : 1;
    const bool dp_head = dp_load && argc > 3 && std::string_view(argv[3]) == "--dp-lm-head";
    const ParallelTopology topology(world, dp_size);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    ModelRuntimeContext context;
    context.model_directory = model;
    context.parallel.tp_size = world; context.parallel.tp_rank = rank;
    context.parallel.attn_dp_size = dp_size;
    context.parallel.local_devices = {rank};
    context.max_sequence_length = 1024;
    context.backend.mamba_radix_cache_strategy = "extra_buffer";  // resolve_server_args
    auto resolved = resolve_glm5_next_runtime_config(config, context);
    int major = 0, minor = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device.index()));
    resolve_glm5_next_device_config(resolved, config, context.backend, major, minor);
    if (dp_forward || dp_scheduler) {
      context.backend.random_seed = 42;
      // Server-wide limits: each attention-DP worker sizes its pools from
      // limit // dp_size, so every shard keeps 2 requests and 4 state slots.
      const auto shards = static_cast<std::size_t>(dp_size);
      context.requested_max_running_requests = 2 * shards;
      context.backend.max_mamba_cache_size = 4 * dp_size;
      context.max_total_tokens = 4 * resolved.page_size;
      context.memory_fraction_static = 0.9;
      context.enable_radix_cache = false;
      context.disable_cuda_graph = !dp_graphs;
      context.disable_prefill_cuda_graph = true;
      context.cuda_graph_batch_sizes = "1,2";
      context.schedule.disable_overlap_schedule = true;
      if (dp_scheduler) {
        // Per shard: 4 requests. The prefill-graph variant decodes 3 rows on
        // one shard, beyond the largest decode bucket: every rank must take
        // the eager path although the global decode vote is true.
        context.requested_max_running_requests = 4 * shards;
        context.backend.max_mamba_cache_size = 8 * dp_size;
        context.max_total_tokens = 16 * resolved.page_size;
        auto scheduled = make_glm5_next_profiled_worker(context, package);
        if (dp_scheduler_prefill) {
          // Serving startup adapters; the test only limits prefill buckets.
          auto& glm = dynamic_cast<Glm5NextTpModelWorker&>(*scheduled);
          auto& target = dynamic_cast<Glm5NextExecutableModel&>(glm.runner().model());
          const auto decode = scheduled->decode_cuda_graph_state().batch_sizes;
          glm.runner().release_cuda_graphs();
          CudaGraphInit init;
          init.prefill = target.prefill_graph_init(glm.runner(), {4, 8, 16}, 16);
          init.decode = target.decode_graph_init(glm.runner(), decode);
          glm.runner().init_cuda_graphs(std::move(init));
          glm.update_runtime_info();
        }
        run_dp_scheduler(std::move(scheduled), context, topology, dp_scheduler_prefill);
        return 0;
      }
      auto worker = make_glm5_next_profiled_worker(context, package);
      auto& runner = dynamic_cast<Glm5NextTpModelWorker&>(*worker).runner();
      if (dp_prefill_graphs) {
        // The same startup adapters as serving; only the test limits buckets.
        // Scheduler admission remains separately gated.
        auto& target = dynamic_cast<Glm5NextExecutableModel&>(runner.model());
        runner.release_cuda_graphs();
        CudaGraphInit init;
        init.prefill = target.prefill_graph_init(runner, {4, 8, 16}, 16);
        init.decode = target.decode_graph_init(runner, {topology.attn_tp_size()});
        runner.init_cuda_graphs(std::move(init));
      }
      const auto attention = runner.attention_tp_group();
      const auto shard = topology.attn_dp_rank(rank);
      if (attention->rank() != topology.attn_tp_rank(rank) ||
          attention->world_size() != topology.attn_tp_size())
        throw std::runtime_error("profiled worker lost attention subgroup geometry");
      const auto captured = worker->decode_cuda_graph_state();
      if (dp_graphs && (captured.capture_count == 0 ||
          captured.capture_count != captured.captured_graphs.size()))
        throw std::runtime_error("DP graph startup did not capture its resolved buckets");
      // Fresh sequences exercise unequal prefill, aligned decode padding and
      // alternating idle shards through the actual loaded decoder/MLP stack.
      // Interleave eager vetoes before/after each replay case: distinguish
      // capture-time mutation, ordinary replay and idle-peer transitions.
      const int cells = dp_prefill_graphs ? 2 * (dp_size + 1) + 1 : dp_size + 1;
      for (int index = 0; index < cells; ++index) {
        const int cell = !dp_prefill_graphs ? index : index % 2 ? index / 2 : -1 - index / 2;
        const bool veto = cell < 0;
        const bool active = cell == 0 || veto || shard == cell - 1;
        const auto length = 3 + 2 * shard;
        std::vector<std::int32_t> locations;
        if (active) {
          worker->begin_external_sequence(1, 1, 0);
          worker->clear_recurrent_slot(1);
          for (int i = 0; i < length + 3; ++i) locations.push_back(resolved.page_size + i);
          worker->assign_kv_locations(1, 0, locations);
        }
        for (int step = 0; step < 4; ++step) {
          ScheduleBatch sb;
          sb.forward_mode = !active ? ForwardMode::IDLE :
              step == 0 ? ForwardMode::EXTEND : ForwardMode::DECODE;
          sb.is_extend_in_batch = step == 0;
          sb.can_run_decode_cuda_graph = dp_graphs && step > 0;
          sb.can_run_dp_prefill_cuda_graph = dp_prefill_graphs && step == 0 && !veto;
          sb.global_num_tokens = std::vector<std::int64_t>(dp_size, 0);
          sb.global_num_tokens_for_logprob = std::vector<std::int64_t>(dp_size, 0);
          for (int peer = 0; peer < dp_size; ++peer) if (cell == 0 || veto || peer == cell - 1) {
            (*sb.global_num_tokens)[peer] = step == 0 ? 3 + 2 * peer : 1;
            (*sb.global_num_tokens_for_logprob)[peer] = 1;
          }
          if (active) {
            sb.input_ids.assign(step == 0 ? length : 1, 17 * shard + step + 1);
            sb.req_pool_indices = {1}; sb.seq_lens = {length + step};
            if (step == 0) {
              sb.out_cache_loc.assign(locations.begin(), locations.begin() + length);
              sb.extend_seq_lens = std::vector<std::int32_t>{static_cast<std::int32_t>(length)};
              sb.extend_prefix_lens = std::vector<std::int32_t>{0};
            } else sb.out_cache_loc = {locations.at(length + step - 1)};
          }
          auto batch = ForwardBatch::init_new(sb, device);
          const auto result = [&] {
            try {
              std::cerr << "rank=" << rank << " DP cell=" << cell << " step=" << step << " begin" << std::endl;
              return worker->forward(batch);
            } catch (const std::exception& error) {
              // Report before CUDA-owning objects unwind: sticky device errors
              // can otherwise replace the original exception during destruction.
              std::cerr << "rank=" << rank << " DP cell=" << cell << " step=" << step
                        << " forward failed: " << error.what() << std::endl;
              throw;
            }
          }();
          const auto logits = result.logits_output.next_token_logits;
          const bool finite = logits.defined() && at::isfinite(logits).all().item<bool>();
          const bool valid = logits.defined() && logits.sizes() == at::IntArrayRef({active ? 1 : 0, config.integer("vocab_size")}) &&
              finite && result.can_run_graph ==
                  ((dp_graphs && step > 0) || (dp_prefill_graphs && step == 0 && !veto));
          const bool restored = batch.forward_mode == sb.forward_mode && batch.batch_size == (active ? 1 : 0);
          if (!valid || !restored) {
            std::cerr << "rank=" << rank << " DP cell=" << cell << " step=" << step
                      << " logits=" << (logits.defined() ? logits.sizes() : at::IntArrayRef{})
                      << " finite=" << finite << " graph=" << result.can_run_graph
                      << " mode=" << to_string(batch.forward_mode) << " batch=" << batch.batch_size << std::endl;
          }
          // Reach one common failure decision before any attention subgroup
          // starts its next collective, including on idle shards.
          std::vector<at::Tensor> validity{at::full({1}, valid && restored ? 1 : 0,
              at::TensorOptions().dtype(at::kInt).device(device))};
          runner.group()->all_reduce_min(validity);
          if (!validity.front().item<int>())
            throw std::runtime_error("DP worker produced invalid local logits or failed to restore batch ownership");
          if (active) {
            const auto peers = attention->all_gather(logits);
            for (int peer = 0; peer < attention->world_size(); ++peer)
              if (!at::equal(peers.narrow(1, peer * config.integer("vocab_size"), config.integer("vocab_size")), logits))
                throw std::runtime_error("DP worker attention peers disagree on logits");
          }
          C10_CUDA_CHECK(cudaDeviceSynchronize());
          runner.group()->barrier();
          std::cout << "rank=" << rank << " DP cell=" << cell << " step=" << step << " passed" << std::endl;
        }
        if (active) worker->end_kv_sequence(1);
        runner.reset_state();
      }
      const auto replayed = worker->decode_cuda_graph_state();
      if (dp_graphs && (replayed.replay_count != captured.replay_count + 3 * cells ||
          replayed.capture_count != captured.capture_count ||
          replayed.captured_graphs != captured.captured_graphs))
        throw std::runtime_error("DP graph did not replay every active/idle decode without recapture");
      if (dp_prefill_graphs && runner.captured_prefill_buckets() !=
          std::vector<std::int64_t>({4, 8, 16}))
        throw std::runtime_error("DP prefill replay changed startup buckets");
      worker->shutdown_collectives();
      std::cout << "PASS rank " << rank << ": profiled GLM DP unequal/idle forwards graphs=" << dp_graphs << "\n";
      return 0;
    }
    if (argc > 1 && !dp_load) {
      const bool graphs = std::string_view(argv[1]) == "--graphs";
      const bool overlap = std::string_view(argv[1]) == "--overlap";
      const bool hicache_graphs = std::string_view(argv[1]) == "--hicache-graphs";
      const bool prefill_graphs = std::string_view(argv[1]) == "--prefill-graphs" || hicache_graphs;
      // Exercise the ModelRunner dispatch and request-placement hooks the
      // scheduler uses.
      // Bound the smoke's pool sizes; production uses the same profiler with
      // the actual server flags and GPU-derived defaults.
      context.backend.random_seed = 42;
      // Exercise post-load expansion beyond the vision constructor's cache.
      context.max_sequence_length = 16384;
      context.requested_max_running_requests = 1;
      context.backend.max_mamba_cache_size = 2;
      context.max_total_tokens = resolved.page_size;
      context.memory_fraction_static = 0.9;
      context.enable_radix_cache = false;
      // Exercise production collective dispatch, including graph registration.
      context.disable_custom_all_reduce = false;
      context.disable_cuda_graph = true;
      context.schedule.disable_overlap_schedule = true;
      auto worker = make_glm5_next_profiled_worker(context, package);
      auto& runner=dynamic_cast<Glm5NextTpModelWorker&>(*worker).runner();
      // Production handoff must describe the live compact DSA/KDA pools,
      // rather than copies or speculative scratch. Assembly validates all
      // component and derived-index layer routes against these tensors.
      HiCacheArguments host_args;
      host_args.hicache_io_backend = "direct";
      host_args.hicache_mem_layout = "page_first_direct";
      auto host_inputs = describe_hicache_device_pools(worker->get_hicache_device_pools(), host_args);
      const auto& host_full = std::get<MLAHostStackPool>(host_inputs.full);
      const auto full_ids = config.full_attention_layer_ids();
      const auto state_ids = config.linear_layer_ids();
      if (!host_inputs.state || host_full.layer_mapping.size() != full_ids.size() ||
          host_inputs.state->layer_ids != std::vector<int>(state_ids.begin(), state_ids.end()) ||
          host_full.device_capacity != static_cast<std::int64_t>(context.max_total_tokens))
        throw std::runtime_error("GLM HiCache handoff changed live capacity or layer routes");
      for (std::size_t i = 0; i < full_ids.size(); ++i)
        if (host_full.layer_mapping.at(static_cast<int>(full_ids[i])) != static_cast<int>(i))
          throw std::runtime_error("GLM HiCache handoff lost compact MLA layer order");
      LayerDoneCounter loads(static_cast<int>(config.integer("num_hidden_layers")),
          [] { return std::make_shared<LoadWait>(); });
      const auto reservation = runner.model().rotary_cache_reservation();
      if (runner.pre_model_load_available_bytes() <= 0 || reservation.caches.empty())
        throw std::runtime_error("GLM did not adopt shared memory profiling/RoPE reservation");
      if (!runner.expert_location_metadata() ||
          runner.expert_location_metadata()->physical_to_logical_map.size(0) !=
              config.integer("num_hidden_layers"))
        throw std::runtime_error("GLM did not initialize shared expert-location metadata");
      for (const auto* cache : reservation.caches)
        if (cache->cos_sin_cache.size(0) != rope_cache_reserve_tokens(
                context.max_sequence_length, 0, 0))
          throw std::runtime_error("GLM vision RoPE was not expanded before pool profiling");
      worker->begin_external_sequence(1, 1, 0);
      worker->clear_recurrent_slot(1);
      // Page zero is padding; the first active allocator page starts here.
      std::vector<std::int32_t> locations;
      for (int i = 0; i < 65; ++i) locations.push_back(resolved.page_size + i);
      worker->assign_kv_locations(1, 0, locations);
      auto sb = ScheduleBatch{};
      sb.forward_mode = ForwardMode::EXTEND;
      sb.input_ids = std::vector<std::int64_t>(61, 1);
      sb.req_pool_indices = {1}; sb.seq_lens = {61};
      sb.out_cache_loc.assign(locations.begin(), locations.begin() + 61);
      sb.extend_seq_lens = std::vector<std::int32_t>{61};
      sb.extend_prefix_lens = std::vector<std::int32_t>{0};
      const auto initial = sb;
      std::vector<at::Tensor> eager;
      std::vector<std::int64_t> eager_tokens;
      const auto run = [&](bool graph) {
      sb = initial;
      for (int step = 0; step < 5; ++step) {
        auto batch = ForwardBatch::init_new(sb, device);
        auto result = worker->forward(batch);
        if (hicache_graphs && graph && step == 0)
          for (auto layer : state_ids)
            if (std::static_pointer_cast<LoadWait>(loads.event(0).load_event(layer))->waits == 0)
              throw std::runtime_error("GLM prefill graph bypassed a recurrent load dependency");
        auto output = result.logits_output.next_token_logits;
        if (output.sizes() != at::IntArrayRef({1, config.integer("vocab_size")}) ||
            !at::isfinite(output).all().item<bool>())
          throw std::runtime_error("full GLM forward produced invalid logits");
        const auto token = output.argmax(-1).item<std::int64_t>();
        if (!graph) { eager.push_back(output.clone()); eager_tokens.push_back(token); }
        else {
          if ((step > 0 || prefill_graphs) != result.can_run_graph)
            throw std::runtime_error("GLM decode graph smoke did not use the expected execution path");
          std::cout << "rank=" << rank << " step=" << step << " graph/eager max_abs="
              << (output - eager.at(step)).abs().max().item<float>()
              << " eager_token=" << eager.at(step).argmax(-1).item<std::int64_t>()
              << " graph_token=" << token << std::endl;
          // Marlin's atomic split-K is nondeterministic in both modes. This
          // lifecycle test reports fixed-context differences; the ten-launch
          // parity gate, not native-vs-native equality, judges numerical parity.
        }
        std::cout << "rank=" << rank << " step=" << step << " token=" << token << " graph=" << graph << std::endl;
        if (step == 4) break;
        sb = ScheduleBatch{}; sb.forward_mode = ForwardMode::DECODE;
        sb.input_ids = {graph ? eager_tokens.at(step) : token};
        sb.req_pool_indices = {1}; sb.seq_lens = {62 + step};
        sb.out_cache_loc = {locations.at(61 + step)};
      }
      worker->end_kv_sequence(1);
      runner.reset_state();
      };
      run(false);
      const auto group = runner.group();
      const auto eager_collectives = group->custom_all_reduce_calls();
      if (graphs || overlap || prefill_graphs) {
        auto& target = dynamic_cast<Glm5NextExecutableModel&>(runner.model());
        // Recapture on the started runner (its startup captured none).
        runner.release_cuda_graphs();
        CudaGraphInit init;
        if(prefill_graphs) init.prefill = target.prefill_graph_init(runner,{64,128},128,hicache_graphs);
        init.decode = target.decode_graph_init(runner, {2});
        runner.init_cuda_graphs(std::move(init));
        dynamic_cast<Glm5NextTpModelWorker&>(*worker).update_runtime_info();
        if (worker->info().prefill_cuda_graph_bs !=
            std::optional{runner.captured_prefill_buckets()})
          throw std::runtime_error("GLM worker did not report its captured prefill buckets");
        worker->begin_external_sequence(1, 1, 0);
        worker->clear_recurrent_slot(1);
        worker->assign_kv_locations(1, 0, locations);
        if (hicache_graphs) {
          host_inputs.register_layer_counter(&loads);
          loads.set_consumer(0);
        }
        run(true);
        host_inputs.register_layer_counter(nullptr);
        if (eager_collectives && group->custom_all_reduce_calls() <= eager_collectives)
          throw std::runtime_error("GLM graph capture bypassed its custom all-reduce");
        if (overlap) {
        worker->begin_external_sequence(1, 1, 0);
          worker->clear_recurrent_slot(1);
          worker->assign_kv_locations(1, 0, locations);
          auto prefill = ForwardBatch::init_new(initial, device);
          auto token = worker->forward(prefill).logits_output.next_token_logits.argmax(-1).item<std::int64_t>();
          ResolvedSamplingParameters params;
          params.top_k = 1; params.return_logprobs = true;
          params.top_logprobs = 3;
          const std::vector<SamplingRow> rows{{&params}};
          const SamplingBatchInfo sampling(rows, config.integer("vocab_size"), device, nullptr, false);
          const std::vector<std::int64_t> slots{1}, track{2};
          auto first = worker->launch_decode_step(slots, std::vector<std::int64_t>{61},
              std::vector<std::int64_t>{token}, track, &sampling);
          if (!first) throw std::runtime_error("GLM overlap graph step did not launch");
          auto expected_first = first->logits.argmax(-1);
          const auto collect = [&](DecodeStep& step, const at::Tensor& expected) {
            auto result = worker->collect_decode_step(step);
            if (result.size() != 1 || result[0].token_id != expected.item<std::int64_t>() ||
                !result[0].logprob || !std::isfinite(*result[0].logprob) || result[0].top_logprobs.size() != 3)
              throw std::runtime_error("GLM overlap sample differs from its own logits or lacks finite logprobs");
          };
          for (int step = 2; step <= 4; ++step) {
            // Launch from the previous device token before collecting it;
            // sample this step only after collecting the preceding result.
            auto next = worker->launch_decode_step(slots, std::vector<std::int64_t>{60 + step},
                std::vector<std::int64_t>{-1}, track, nullptr);
            if (!next) throw std::runtime_error("GLM overlap continuation did not launch");
            auto expected_next = next->logits.argmax(-1);
            collect(*first, expected_first);
            worker->sample_decode_step(*next, sampling);
            first = std::move(next);
            expected_first = std::move(expected_next);
          }
          collect(*first, expected_first);
          worker->end_kv_sequence(1); runner.reset_state();
          std::cout << "PASS rank " << rank << ": overlap device handoff, delayed sampling, tracking and logprobs\n";
        }
        const auto state = worker->decode_cuda_graph_state();
        if (state.capture_count != 1 || state.replay_count != (overlap ? 8 : 4) ||
            worker->decode_cuda_graph_node_count({ForwardMode::DECODE, 1, 2, 0}) == 0)
          throw std::runtime_error("GLM decode graph counters/nodes disagree with executed steps");
        worker->invalidate_decode_cuda_graphs();
      }
      runner.group()->barrier();
      std::cout << "PASS rank " << rank << ": full target prefill and four decode steps"
          << (graphs || prefill_graphs ? ", shared graphs with fixed-context diagnostics" : "") << '\n';
      worker->shutdown_collectives();
      return 0;
    }
    auto group = std::make_shared<NcclGroup>(std::vector<int>{rank}, "", nullptr, 1,
        config.integer("hidden_size"), true);
    auto attn_group = dp_load ? create_attention_tp_group(group, topology) : group;
    std::optional<DpAttentionLogitsContext> dp_context;
    if (dp_load) dp_context = DpAttentionLogitsContext{
        {topology, rank, config.integer("hidden_size")}, group, attn_group};
    auto kernels = std::make_shared<PackageKernels>(package, rank);
    AutotuneTable tuning(json::parse("{}"));
    auto pools = make_glm5_next_pools(config, resolved, device, resolved.page_size, 1, 1, 1);
    auto bindings = make_glm5_next_model_bindings(model, config, pools, kernels, tuning,
        device, {rank, world}, group, std::make_shared<TopkV2Ops>(*package, rank), {},
        {resolved.linear_decode_backend,resolved.linear_prefill_backend,resolved.linear_verify_backend},
        resolved.moe_runner_backend, dp_context, dp_head);
    bindings.load_weights();
    // The checkpoint loader must find every target/vision parameter and every
    // expert shard before this point. Exercise the loaded outer model too.
    TorchCheckpoint checkpoint(model);
    std::string embedding_name;
    for (const auto& name : checkpoint.tensor_names())
      if (glm5_next_parameter_name(name) == "model.embed_tokens.weight") embedding_name = name;
    if (embedding_name.empty()) throw std::runtime_error("checkpoint embedding is missing");
    for (int uneven = 0; uneven < (dp_load ? 2 : 1); ++uneven) {
      std::vector<std::int64_t> counts(dp_size, 1);
      if (uneven) for (int shard = 0; shard < dp_size; ++shard) counts[shard] = 2 * shard;
      const auto shard = topology.attn_dp_rank(rank), rows = counts[shard];
      ForwardBatch batch; batch.forward_mode = rows ? ForwardMode::DECODE : ForwardMode::IDLE;
      batch.batch_size = rows;
      // Different token IDs on each DP shard detect a full-TP embedding reduction.
      batch.input_ids = at::arange(rows, at::TensorOptions().device(device).dtype(at::kLong)) + 17 * shard;
      if (dp_load) {
        batch.global_num_tokens_for_logprob_cpu = counts;
        batch.global_num_tokens_for_logprob_gpu = at::tensor(counts, batch.input_ids.options());
      }
      auto hidden = bindings.embed(batch);
      if (hidden.sizes() != at::IntArrayRef({rows, config.integer("hidden_size")}))
        throw std::runtime_error("loaded embedding has wrong hidden geometry");
      const auto expected = checkpoint.view(embedding_name).narrow(0, 17 * shard, rows).to(device);
      if (!at::equal(hidden, expected))
        throw std::runtime_error("attention-TP embedding differs from literal checkpoint rows");
      auto logits = bindings.logits(hidden, batch, {});
      if (logits.next_token_logits.sizes() != at::IntArrayRef({rows, config.integer("vocab_size")}) ||
          !at::isfinite(logits.next_token_logits).all().item<bool>())
        throw std::runtime_error("loaded head produced invalid local full-vocabulary logits");
      if (rows && attn_group->world_size() > 1) {
        auto peers = attn_group->all_gather(logits.next_token_logits);
        for (int peer = 0; peer < attn_group->world_size(); ++peer)
          if (!at::equal(peers.narrow(1, peer * config.integer("vocab_size"), config.integer("vocab_size")),
                         logits.next_token_logits))
            throw std::runtime_error("attention peers disagree on loaded-head logits");
      }
    }
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    group->barrier();
    std::cout << "PASS rank " << rank << ": complete target/vision load, embedding and final norm/head\n";
    if (attn_group != group) attn_group->shutdown();
    group->shutdown();
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
