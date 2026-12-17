#pragma once
#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"

// Full checkpoint, real scheduler/cache/sampler and NCCL groups. Each attention
// shard receives different requests; all ranks must reach every global vote.
inline void run_dp_scheduler(std::unique_ptr<qvac_grid::TpModelWorker> worker,
    const qvac_grid::ModelRuntimeContext& context,
    const qvac_grid::ParallelTopology& topology, bool prefill_graphs = false) {
  using namespace qvac_grid;
  const auto rank = context.parallel.tp_rank;
  const auto shard = topology.attn_dp_rank(rank);
  auto& loaded_worker = *worker;
  auto& runner = dynamic_cast<Glm5NextTpModelWorker&>(*worker).runner();
  const auto group = runner.group();
  const auto attention = runner.attention_tp_group();
  auto& model = dynamic_cast<Glm5NextExecutableModel&>(runner.model());
  SchedulerLoopConfig config;
  config.model_directory = context.model_directory;
  config.device = context.parallel.local_devices.front();
  config.max_sequence_length = context.max_sequence_length;
  config.enable_radix_cache = false;
  // The server aligns prefill chunks to the checkpoint's KV page geometry.
  config.chunked_prefill_size = std::max<std::int64_t>(64, worker->info().kv_page_size);
  config.random_seed = 42;
  config.schedule.disable_overlap_schedule = true;
  config.schedule.disable_cuda_graph = context.disable_cuda_graph;
  config.schedule.disable_prefill_cuda_graph = !prefill_graphs;
  config.tp_rank = rank;
  config.tp_size = topology.tp_size();
  SchedulerLoop loop(std::move(worker), config);
  loop.set_dp_attention(topology, [](const auto&) -> std::vector<MLPSyncBatchRow::Wire> {
    throw std::runtime_error("normal scheduler used CPU MLP-sync exchange");
  });
  std::size_t submitted = 0, finished = 0, tokens = 0;
  std::size_t graph_epochs = 0, idle_graph_epochs = 0, eager_epochs = 0;
  std::size_t prefill_graph_epochs = 0;
  for (std::uint64_t epoch = 1; epoch <= 30; ++epoch) {
    // Simultaneous unequal prompts make every shard vote on one extend;
    // the common MAX_LEN bucket replays the prefill graph on all ranks.
    if (prefill_graphs && epoch == 1) {
      scheduler_ipc::TokenizedGenerateReqInput request;
      request.request_id = "dp" + std::to_string(shard) + "-prefill";
      request.prompt_token_ids.assign(5 + 3 * shard, 17 * shard + 3);
      request.sampling.max_new_tokens = 6;
      request.sampling.ignore_eos = true;
      request.sampling.temperature = 0;
      request.stream = true;
      if (!loop.submit(request)) throw std::runtime_error("loaded DP scheduler refused request");
      ++submitted;
    }
    // A late request on only one shard guarantees idle-peer decode replay.
    if (epoch == static_cast<std::uint64_t>(2 + shard) ||
        epoch == static_cast<std::uint64_t>(topology.attn_dp_size() + 3) ||
        (!context.disable_cuda_graph && epoch == 20 && shard == 0)) {
      scheduler_ipc::TokenizedGenerateReqInput request;
      request.request_id = "dp" + std::to_string(shard) + "-" + std::to_string(epoch);
      request.prompt_token_ids.assign(epoch == 3 ? config.chunked_prefill_size + 7 : 7,
                                     17 * shard + 1);
      request.sampling.max_new_tokens = 6;
      request.sampling.ignore_eos = true;
      request.sampling.temperature = 0;
      request.stream = true;
      if (!loop.submit(request)) throw std::runtime_error("loaded DP scheduler refused request");
      ++submitted;
    }
    const auto before = loaded_worker.decode_cuda_graph_state();
    const auto active_before = loop.active_request_count();
    const auto prefill_before = model.prefill_graph_replays();
    const auto result = loop.execute_epoch({epoch, {}}, {});
    const auto after = loaded_worker.decode_cuda_graph_state();
    const bool prefill_replayed = model.prefill_graph_replays() > prefill_before;
    if (prefill_replayed && !prefill_graphs)
      throw std::runtime_error("disabled prefill graph replayed");
    prefill_graph_epochs += prefill_replayed;
    if (result.should_exit) throw std::runtime_error("loaded DP scheduler exited early");
    const bool replayed = after.replay_count > before.replay_count;
    if ((result.output && replayed != result.output->runtime_metrics.cuda_graph_used_this_epoch) ||
        after.capture_count != before.capture_count)
      throw std::runtime_error("DP scheduler graph reporting or capture consensus diverged");
    if (replayed) {
      ++graph_epochs;
      if (active_before == 0) ++idle_graph_epochs;
    } else if (active_before != 0) ++eager_epochs;
    auto graph_witness = at::full({1}, (replayed ? 1 : 0) + (prefill_replayed ? 2 : 0),
        at::TensorOptions().dtype(at::kLong).device(at::Device(at::kCUDA, config.device)));
    const auto graph_peers = group->all_gather(graph_witness).cpu();
    if (!at::all(graph_peers == graph_witness.cpu()).item<bool>())
      throw std::runtime_error("DP shards chose different graph/eager paths");
    std::vector<std::int64_t> local_ids;
    if (result.output) {
      for (const auto& ids : result.output->output_token_ids) {
        tokens += ids.size();
        local_ids.insert(local_ids.end(), ids.begin(), ids.end());
      }
      for (const auto& reason : result.output->finish_reasons) if (reason) {
        if (reason->kind != scheduler_ipc::FinishReasonKind::Length)
          throw std::runtime_error("loaded DP request failed");
        ++finished;
      }
    }
    // Fixed-size witness checks sampling and retirement within each shard,
    // including epochs where that shard has no output.
    auto witness = at::full({16}, -1, at::TensorOptions().dtype(at::kLong));
    if (local_ids.size() > 12) throw std::runtime_error("unexpected smoke output size");
    witness[0] = static_cast<std::int64_t>(tokens);
    witness[1] = static_cast<std::int64_t>(finished);
    witness[2] = static_cast<std::int64_t>(loop.active_request_count());
    std::copy(local_ids.begin(), local_ids.end(), witness.data_ptr<std::int64_t>() + 4);
    const auto peers = attention->all_gather(witness.to(at::Device(at::kCUDA, config.device))).cpu();
    for (int peer = 0; peer < attention->world_size(); ++peer)
      if (!at::equal(peers.narrow(0, peer * 16, 16), witness))
        throw std::runtime_error("attention peers disagree on sampled tokens or request ownership");
    group->barrier();
    std::cout << "rank=" << rank << " scheduler epoch=" << epoch
              << " tokens=" << tokens << " finished=" << finished << std::endl;
  }
  const std::size_t expected_requests = (!context.disable_cuda_graph && shard == 0 ? 3 : 2) +
      (prefill_graphs ? 1 : 0);
  if (submitted != expected_requests || finished != submitted || tokens != submitted * 6 ||
      loop.active_request_count() != 0)
    throw std::runtime_error("loaded DP scheduler lost requests, tokens or ownership");
  if (context.disable_cuda_graph ? graph_epochs != 0 : (graph_epochs == 0 || eager_epochs == 0))
    throw std::runtime_error("loaded DP scheduler did not exercise its graph/eager configuration");
  // Epoch 1 replays; single-shard and oversized chunks stay eager everywhere.
  if (prefill_graphs && prefill_graph_epochs == 0)
    throw std::runtime_error("loaded DP scheduler never replayed its prefill graph");
  const auto idle_graphs = group->all_gather(at::full({1}, static_cast<std::int64_t>(idle_graph_epochs),
      at::TensorOptions().dtype(at::kLong).device(at::Device(at::kCUDA, config.device))));
  if (!context.disable_cuda_graph && idle_graphs.sum().item<std::int64_t>() == 0)
    throw std::runtime_error("loaded DP scheduler did not replay an idle shard");
  scheduler_ipc::SchedulerStep stop{31, {}};
  if (shard == 1) stop.inputs.emplace_back(scheduler_ipc::Shutdown{"DP smoke complete"});
  if (!loop.execute_epoch(stop, {}).should_exit)
    throw std::runtime_error("loaded DP scheduler shutdown was not unanimous");
  runner.shutdown_collectives();
  std::cout << "PASS rank " << rank << ": loaded DP scheduler, sampling and shutdown\n";
}
