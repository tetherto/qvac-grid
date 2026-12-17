#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#ifndef QVAC_GRID_QWEN_GENERATION_SOURCE
#error "QVAC_GRID_QWEN_GENERATION_SOURCE must name qwen_generation.cpp"
#endif
#ifndef QVAC_GRID_SCHEDULER_PROCESS_SOURCE
#error "QVAC_GRID_SCHEDULER_PROCESS_SOURCE must name scheduler_process.cpp"
#endif
#ifndef QVAC_GRID_SCHEDULER_LOOP_SOURCE
#error "QVAC_GRID_SCHEDULER_LOOP_SOURCE must name scheduler_loop.cpp"
#endif
#ifndef QVAC_GRID_QWEN_DECODE_GRAPH_SOURCE
#error "QVAC_GRID_QWEN_DECODE_GRAPH_SOURCE must name qwen_decode_cuda_graph.cpp"
#endif
#ifndef QVAC_GRID_CUDA_GRAPH_RUNNER_SOURCE
#error "QVAC_GRID_CUDA_GRAPH_RUNNER_SOURCE must name cuda_graph_runner.cpp"
#endif
#ifndef QVAC_GRID_RANK_WORKER_SOURCE
#error "QVAC_GRID_RANK_WORKER_SOURCE must name rank_worker.cpp"
#endif
#ifndef QVAC_GRID_QWEN_RANK_WORKER_HEADER
#error "QVAC_GRID_QWEN_RANK_WORKER_HEADER must name qwen_rank_worker.h"
#endif
#ifndef QVAC_GRID_MODEL_RUNNER_SOURCE
#error "QVAC_GRID_MODEL_RUNNER_SOURCE must name model_runner.cpp"
#endif
#ifndef QVAC_GRID_MODEL_RUNNER_HEADER
#error "QVAC_GRID_MODEL_RUNNER_HEADER must name model_runner.h"
#endif
#ifndef QVAC_GRID_QWEN_EXECUTABLE_MODEL_SOURCE
#error "QVAC_GRID_QWEN_EXECUTABLE_MODEL_SOURCE must name qwen_executable_model.cpp"
#endif
#ifndef QVAC_GRID_QWEN_EXECUTABLE_MODEL_HEADER
#error "QVAC_GRID_QWEN_EXECUTABLE_MODEL_HEADER must name qwen_executable_model.h"
#endif
#ifndef QVAC_GRID_NCCL_GROUP_SOURCE
#error "QVAC_GRID_NCCL_GROUP_SOURCE must name nccl_group.cpp"
#endif
#ifndef QVAC_GRID_PROJECT_CMAKE_SOURCE
#error "QVAC_GRID_PROJECT_CMAKE_SOURCE must name CMakeLists.txt"
#endif

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::size_t count_occurrences(const std::string &text,
                              const std::string &needle) {
  std::size_t count = 0;
  for (std::size_t offset = 0;
       (offset = text.find(needle, offset)) != std::string::npos;
       offset += needle.size()) {
    ++count;
  }
  return count;
}

} // namespace

int main() {
  try {
    std::ifstream input(QVAC_GRID_QWEN_GENERATION_SOURCE);
    require(input.good(), "could not open qwen_generation.cpp");
    const std::string source((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
    // The rank processes, their launcher and supervisor are the shared
    // scheduler-process layer, reached through the shared SchedulerEngine;
    // Qwen4Exp only provides its TpModelWorker and typed engine options.
    std::ifstream process_input(QVAC_GRID_SCHEDULER_PROCESS_SOURCE);
    require(process_input.good(), "could not open scheduler_process.cpp");
    const std::string process_source(
        (std::istreambuf_iterator<char>(process_input)),
        std::istreambuf_iterator<char>());
    require(source.find("SchedulerEngine") != std::string::npos &&
                source.find("make_scheduler_engine_options(") != std::string::npos &&
                source.find("run_scheduler_process(") == std::string::npos &&
                source.find("std::make_unique<SchedulerLoop>(") ==
                    std::string::npos &&
                source.find("std::make_unique<QwenTpModelWorker>(") !=
                    std::string::npos &&
                source.find("::posix_spawn(") == std::string::npos &&
                source.find("ncclGetUniqueId") == std::string::npos &&
                source.find("follower_controls") == std::string::npos,
            "Qwen4Exp does not run on the shared scheduler processes");

    const std::string legacy_socket = "socket"
                                      "pair(";
    const std::string legacy_send = "send_"
                                    "all(";
    const std::string legacy_receive = "receive_"
                                       "all(";
    for (const std::string *text : {&source, &process_source}) {
      require(text->find(legacy_socket) == std::string::npos &&
                  text->find(legacy_send) == std::string::npos &&
                  text->find(legacy_receive) == std::string::npos,
              "legacy byte-stream transport remains");
      require(text->find("Request"
                         "Header") == std::string::npos &&
                  text->find("Ready"
                             "Header") == std::string::npos &&
                  text->find("Response"
                             "Header") == std::string::npos,
              "legacy raw framing remains");
      require(text->find("::fork()") == std::string::npos &&
                  text->find("::_exit(") == std::string::npos &&
                  text->find("write_full_fd") == std::string::npos &&
                  text->find("read_full_fd") == std::string::npos,
              "fork-only rank execution or legacy pipe bootstrap remains");
    }

    const std::size_t endpoint_initialization =
        process_source.find("endpoints_(");
    const std::size_t process_spawn = process_source.find("::posix_spawn(");
    const std::size_t parent_context = process_source.find(
        "parent_context_ = std::make_unique<ipc::Context>()");
    require(endpoint_initialization != std::string::npos &&
                process_spawn != std::string::npos &&
                parent_context != std::string::npos &&
                endpoint_initialization < process_spawn &&
                process_spawn < parent_context,
            "parent endpoint/spawn/context order changed");
    const std::size_t worker_entrypoint =
        process_source.find("int run_scheduler_process(");
    const std::size_t rank_zero_bootstrap = process_source.find(
        "ncclGetUniqueId(&unique_id)", worker_entrypoint);
    const std::size_t worker_execution =
        process_source.find("return scheduler_main(", worker_entrypoint);
    const std::size_t parent_implementation =
        process_source.find("class SchedulerProcessGroup::Impl");
    require(worker_entrypoint != std::string::npos &&
                rank_zero_bootstrap != std::string::npos &&
                worker_execution != std::string::npos &&
                parent_implementation != std::string::npos &&
                rank_zero_bootstrap < worker_execution &&
                count_occurrences(process_source,
                                  "ncclGetUniqueId(&unique_id)") == 1 &&
                process_source.substr(parent_implementation)
                        .find("ncclGetUniqueId(&unique_id)") ==
                    std::string::npos,
            "NCCL unique ID is not exclusively owned by rank zero");
    require(process_source.find("POSIX_SPAWN_SETPGROUP") != std::string::npos &&
                process_source.find("posix_spawnattr_setpgroup") !=
                    std::string::npos &&
                process_source.find("QVAC_GRID_RANK_WORKER") !=
                    std::string::npos &&
                process_source.find("\"/proc/self/exe\"") != std::string::npos,
            "spawn isolation, process grouping, or executable lookup missing");
    require(process_source.find("posix_spawn_file_actions_adddup2") !=
                    std::string::npos &&
                process_source.find("FD_CLOEXEC") != std::string::npos &&
                process_source.find("O_NONBLOCK") != std::string::npos &&
                process_source.find("receive_rank_zero_bootstrap_id(") !=
                    std::string::npos &&
                process_source.find("options_.startup_timeout") !=
                    std::string::npos,
            "bounded rank-zero bootstrap channel is missing");
    // Model configuration travels as one ServerArgs, not a family-specific
    // argv vocabulary. Its full field round trip has a separate CPU test.
    for (const std::string &option : {"--server-args", "--ingress-path",
                                      "--output-path", "--status-path",
                                      "--acknowledgement-path", "--follower-control-path",
                                      "--rank", "--world-size", "--device",
                                      "--parent-pid", "--consensus-timeout-ms", "--startup-timeout-ms",
                                      "--nccl-unique-id",
                                      "--bootstrap-fd"}) {
      require(count_occurrences(process_source, option) >= 2,
              ("rank-worker input is not serialized and parsed: " + option).c_str());
    }
    require(process_source.find("serialize_server_args(server_args)") != std::string::npos &&
            process_source.find("deserialize_server_args(unique_value())") != std::string::npos &&
            source.find("parse_qwen_rank_arguments") == std::string::npos,
            "rank configuration bypasses shared ServerArgs transport");

    require(process_source.find(
                "follower_controls.push_back(ipc::IpcEndpoint::unique(") !=
                    std::string::npos &&
                process_source.find("follower_controls.at(") !=
                    std::string::npos &&
                count_occurrences(process_source,
                                  "followers.emplace_back(context") ==
                    1,
            "per-follower control endpoint topology changed");
    require(process_source.find("std::thread dispatcher_") !=
                    std::string::npos &&
                process_source.find("start_output_dispatcher()") !=
                    std::string::npos,
            "dedicated parent output dispatcher is missing");
    // Rank consensus check, opt-in: plan and result digests are
    // recorded with assert_same, and rank 0 broadcasts one step per
    // iteration carrying its inputs and timeout aborts.
    require(process_source.find("rank_consensus_checker::configure(") !=
                    std::string::npos &&
                process_source.find("\"plan epoch=\"") != std::string::npos &&
                process_source.find("\"result epoch=\"") !=
                    std::string::npos &&
                process_source.find("execution->poll_timeout_aborts()") !=
                    std::string::npos &&
                process_source.find("PlanAck") == std::string::npos &&
                process_source.find("QVAC_GRID_DISABLE_HOTPATH_RANK_CONSENSUS") ==
                    std::string::npos,
            "plan/result consensus or rank-zero step broadcast is missing");
    require(process_source.find("class SchedulerStepSignal") !=
                    std::string::npos &&
                process_source.find("::sem_init(") != std::string::npos &&
                process_source.find("::sem_post(") != std::string::npos &&
                process_source.find("::sem_wait(") != std::string::npos &&
                process_source.find("kQueueDepth = 256") !=
                    std::string::npos &&
                process_source.find("sem_t capacity") !=
                    std::string::npos &&
                process_source.find("notifications[kQueueDepth]") !=
                    std::string::npos &&
                process_source.find(
                    "const bool payload = !step.inputs.empty()") !=
                    std::string::npos &&
                process_source.find("channels.signal->publish(step.epoch") !=
                    std::string::npos &&
                process_source.find("channels.signal->wait()") !=
                    std::string::npos,
            "empty scheduler steps do not use the lossless shared rank wakeup");
    require(source.find("slot_"
                        "generations_") == std::string::npos &&
                source.find("slots_"
                            "in_use_") == std::string::npos &&
                source.find("assign_"
                            "slot(") == std::string::npos &&
                source.find("release_"
                            "slot(") == std::string::npos,
            "fabricated parent request-slot accounting returned");
    // The shared engine routes rank 0's outputs to their requests.
    std::ifstream engine_input(QVAC_GRID_SCHEDULER_ENGINE_SOURCE);
    require(engine_input.good(), "could not open scheduler_engine.cpp");
    const std::string engine_source(
        (std::istreambuf_iterator<char>(engine_input)),
        std::istreambuf_iterator<char>());
    require(engine_source.find("output.metrics[row].request_slot") !=
                    std::string::npos &&
                engine_source.find("output.metrics[row].request_generation") !=
                    std::string::npos &&
                engine_source.find("output.metrics[row].recurrent_state_slot") !=
                    std::string::npos,
            "rank-zero request ownership metrics are not propagated");

    // The shared scheduler loop (Qwen4Exp's former QwenBatchExecution).
    std::ifstream batch_input(QVAC_GRID_SCHEDULER_LOOP_SOURCE);
    require(batch_input.good(), "could not open scheduler_loop.cpp");
    const std::string batch_source(
        (std::istreambuf_iterator<char>(batch_input)),
        std::istreambuf_iterator<char>());
    require(
        batch_source.find("runtime.request_slot = runtime.lease->slot()") !=
                std::string::npos &&
            batch_source.find(
                "runtime.request_generation = runtime.lease->generation()") !=
                std::string::npos &&
            batch_source.find("runtime.recurrent_state_slot =") !=
                std::string::npos,
        "batch execution no longer captures authoritative ownership");
    require(
        batch_source.find("class DecodeGraphBucket final") ==
                std::string::npos &&
            batch_source.find("class DecodeCudaGraphRunner final") ==
                std::string::npos &&
            batch_source.find("decode_graph_runner_") == std::string::npos &&
            batch_source.find("decode_logits_prepared(") == std::string::npos &&
            batch_source.find("worker_->forward(forward)") !=
                std::string::npos &&
            batch_source.find("translated.can_run_decode_cuda_graph = true") !=
                std::string::npos,
        "scheduler-local graph execution or ModelRunner bypass returned");
    require(engine_source.find("cuda_graph_used_this_epoch") != std::string::npos &&
                engine_source.find("cuda_graph_captured_this_epoch") !=
                    std::string::npos &&
                engine_source.find("cuda_graph_capture_count") != std::string::npos &&
                engine_source.find("cuda_graph_replay_count") != std::string::npos &&
                engine_source.find("concurrent_batch_cuda_graph_used") !=
                    std::string::npos,
            "authoritative graph-bucket metrics are not propagated");

    std::ifstream worker_input(QVAC_GRID_RANK_WORKER_SOURCE);
    require(worker_input.good(), "could not open rank_worker.cpp");
    const std::string worker_source(
        (std::istreambuf_iterator<char>(worker_input)),
        std::istreambuf_iterator<char>());
    require(
        worker_source.find("adapter->rank_worker_factory()") !=
                std::string::npos &&
            worker_source.find("make_scheduler_loop_config(rank_args)") !=
                std::string::npos &&
            worker_source.find("run_scheduler_process(") != std::string::npos &&
            worker_source.find("std::make_unique<SchedulerLoop>(") !=
                std::string::npos &&
            worker_source.find("fork") == std::string::npos,
        "rank-worker executable does not delegate to the shared entrypoint");

    std::ifstream header_input(QVAC_GRID_QWEN_RANK_WORKER_HEADER);
    require(header_input.good(), "could not open qwen_rank_worker.h");
    const std::string header_source(
        (std::istreambuf_iterator<char>(header_input)),
        std::istreambuf_iterator<char>());
    require(header_source.find("make_qwen_rank_worker") != std::string::npos,
            "rank-worker entrypoint is not exposed");

    std::ifstream runner_input(QVAC_GRID_MODEL_RUNNER_SOURCE);
    require(runner_input.good(), "could not open model_runner.cpp");
    const std::string runner_source(
        (std::istreambuf_iterator<char>(runner_input)),
        std::istreambuf_iterator<char>());
    std::ifstream runner_header_input(QVAC_GRID_MODEL_RUNNER_HEADER);
    require(runner_header_input.good(), "could not open model_runner.h");
    const std::string runner_header_source(
        (std::istreambuf_iterator<char>(runner_header_input)),
        std::istreambuf_iterator<char>());
    std::ifstream graph_input(QVAC_GRID_QWEN_DECODE_GRAPH_SOURCE);
    require(graph_input.good(), "could not open qwen_decode_cuda_graph.cpp");
    const std::string graph_source(
        (std::istreambuf_iterator<char>(graph_input)),
        std::istreambuf_iterator<char>());
    std::ifstream shared_graph_input(QVAC_GRID_CUDA_GRAPH_RUNNER_SOURCE);
    require(shared_graph_input.good(), "could not open cuda_graph_runner.cpp");
    const std::string shared_graph_source(
        (std::istreambuf_iterator<char>(shared_graph_input)),
        std::istreambuf_iterator<char>());
    std::ifstream qwen_model_input(QVAC_GRID_QWEN_EXECUTABLE_MODEL_HEADER);
    require(qwen_model_input.good(), "could not open qwen_executable_model.h");
    const std::string qwen_model_source(
        (std::istreambuf_iterator<char>(qwen_model_input)),
        std::istreambuf_iterator<char>());
    // The generic ModelRunner holds any model. The model retains its static
    // graph inputs; shared workers own decode graphs and greedy speculation.
    std::ifstream qwen_exec_input(QVAC_GRID_QWEN_EXECUTABLE_MODEL_SOURCE);
    require(qwen_exec_input.good(), "could not open qwen_executable_model.cpp");
    const std::string qwen_exec_source(
        (std::istreambuf_iterator<char>(qwen_exec_input)),
        std::istreambuf_iterator<char>());
    require(
        runner_header_source.find(
            "std::unique_ptr<ExecutableModel> model_") != std::string::npos &&
            qwen_model_source.find(
                "std::unique_ptr<QwenDecodeCudaGraphRunner> graphs_") !=
                std::string::npos &&
            qwen_exec_source.find("runner_.forward(batch)") !=
                std::string::npos &&
            qwen_exec_source.find("runner_.decode_relay().launch(") !=
                std::string::npos &&
            graph_source.find("class DecodeGraphModel final : public CudaGraphModel") !=
                std::string::npos &&
            graph_source.find("at::zeros({kQwenPositionRows, key_.batch_size}") !=
                std::string::npos &&
            graph_source.find("logical_slots_.zero_()") != std::string::npos &&
            graph_source.find("recurrent_slots_.zero_()") !=
                std::string::npos &&
            graph_source.find("prepared_ple_.zero_()") != std::string::npos &&
            graph_source.find("decode_logits_prepared(") != std::string::npos &&
            qwen_exec_source.find(
                "decode CUDA graph invalidation requires idle model state") !=
                std::string::npos &&
            batch_source.find("if (original.reqs.size() > 1)") ==
                std::string::npos &&
            graph_source.find("CudaGraphRunner* graphs_") != std::string::npos &&
            graph_source.find("graphs_->invalidate()") != std::string::npos &&
            shared_graph_source.find("graphs_.clear()") != std::string::npos &&
            shared_graph_source.find("++generation_") != std::string::npos &&
            shared_graph_source.find("const ModelCaptureMode capture_mode") !=
                std::string::npos,
        "ModelRunner graph ownership or reserved-row capture changed");
    std::ifstream sample_input(QVAC_GRID_EAGLE_SAMPLE_SOURCE);
    const std::string sample_source((std::istreambuf_iterator<char>(sample_input)),
                                    std::istreambuf_iterator<char>());
    std::ifstream eagle_input(QVAC_GRID_EAGLE_WORKER_SOURCE);
    require(eagle_input.good(), "could not open eagle_worker.cpp");
    const std::string eagle_source((std::istreambuf_iterator<char>(eagle_input)),
                                  std::istreambuf_iterator<char>());
    require(
        qwen_model_source.find("speculative_decode_greedy_batch(") !=
                std::string::npos &&
            qwen_model_source.find("SpeculativeDraftModel* draft_") != std::string::npos &&
            qwen_model_source.find("std::unique_ptr<EagleWorker>") == std::string::npos &&
            source.find("create_worker(model,") != std::string::npos &&
            graph_source.find("public SpeculativeGraphInput") != std::string::npos &&
            graph_source.find("MultiDeviceCudaGraph graph_") == std::string::npos &&
            graph_source.find("target_verify_graphs_") == std::string::npos &&
            qwen_exec_source.find("draft_runner().bind_draft_paged_pools()") != std::string::npos &&
            qwen_exec_source.find("runner_.forward_prepared(dispatch)") != std::string::npos &&
            runner_header_source.find("QwenMtpModel") == std::string::npos &&
            // EAGLE verify/commit for single and batched requests:
            // TARGET_VERIFY, draft and draft-extend graphs, the GPU
            // acceptance and the speculative-state scatter commit.
            qwen_exec_source.find("graphs_->execute_target_verify(") !=
                std::string::npos &&
            qwen_exec_source.find("->execute_mtp_draft(") !=
                std::string::npos &&
            qwen_exec_source.find("graphs_->execute_mtp_extend(") !=
                std::string::npos &&
            qwen_exec_source.find("commit_speculative_states(") !=
                std::string::npos &&
            qwen_exec_source.find("eagle_worker_->launch(") != std::string::npos &&
            qwen_exec_source.find("eagle_worker_->collect(") != std::string::npos &&
            eagle_source.find("verify(candidates, verified.logits, bases, sampling, tree)") !=
                std::string::npos &&
            sample_source.find("ops.verify_tree_greedy(") != std::string::npos &&
            eagle_source.find("peer_ready.block(root_stream)") != std::string::npos &&
            qwen_exec_source.find("model_->prefill_packed_output(ids") ==
                std::string::npos &&
            qwen_exec_source.find("proposal_matrix.to(at::kCPU)") ==
                std::string::npos &&
            qwen_exec_source.find("target_matrix.to(at::kCPU)") ==
                std::string::npos &&
            graph_source.find("class MtpDraftGraphBucket final") !=
                std::string::npos &&
            graph_source.find("stage_rows(seed_step_state_[rank]") !=
                std::string::npos &&
            // Speculative graphs replay at the configured CUDA graph batch
            // sizes, padded to the smallest bucket.
            graph_source.find("pad_decode_graph_batch(state_index.size(0)") !=
                std::string::npos &&
            qwen_exec_source.find("speculative_draft_graph_output(") !=
                std::string::npos &&
            qwen_exec_source.find("speculative_decode_two_graph_output(") ==
                std::string::npos &&
            graph_source.find("execute_mtp_decode_two(") ==
                std::string::npos &&
            batch_source.find("main.reqs.size() == 1 && "
                              "speculative_num_draft_tokens_") ==
                std::string::npos &&
            batch_source.find(
                "model_batch.forward_mode != ForwardMode::DECODE") !=
                std::string::npos &&
            batch_source.find(
                "if (info_.speculative.kind == TpModelWorker::Info::Speculative::Kind::kStep)\n"
                "      config.enable_mixed_prefill_decode = false;") !=
                std::string::npos &&
            batch_source.find("batch=\"") != std::string::npos,
        "generic scheduler-native speculative draft path is missing");
    require(source.find("QVAC_GRID_STARTUP_TRACE") == std::string::npos &&
                process_source.find("QVAC_GRID_STARTUP_TRACE") ==
                    std::string::npos &&
                runner_source.find("QVAC_GRID_STARTUP_TRACE") ==
                    std::string::npos,
            "temporary startup trace logging remains");

    std::ifstream nccl_input(QVAC_GRID_NCCL_GROUP_SOURCE);
    require(nccl_input.good(), "could not open nccl_group.cpp");
    const std::string nccl_source((std::istreambuf_iterator<char>(nccl_input)),
                                  std::istreambuf_iterator<char>());
    require(nccl_source.find("ncclCommInitRank(") != std::string::npos &&
                nccl_source.find("ncclCommInitRankConfig") ==
                    std::string::npos &&
                nccl_source.find("ncclCommGetAsyncError") == std::string::npos,
            "process-rank NCCL initialization is not blocking");

    std::ifstream cmake_input(QVAC_GRID_PROJECT_CMAKE_SOURCE);
    require(cmake_input.good(), "could not open CMakeLists.txt");
    const std::string cmake_source(
        (std::istreambuf_iterator<char>(cmake_input)),
        std::istreambuf_iterator<char>());
    require(cmake_source.find(
                "qvac_grid_rank_worker src/entrypoints/rank_worker.cpp") !=
                    std::string::npos &&
                cmake_source.find("qvac_grid_deepseek_v4_rank_worker") ==
                    std::string::npos &&
                cmake_source.find("qvac_grid_qwen_rank_worker") ==
                    std::string::npos &&
                cmake_source.find(
                    "src/models/qwen4_exp/qwen_decode_cuda_graph.cpp") !=
                    std::string::npos &&
                cmake_source.find(
                    "qvac_grid_rank_worker PRIVATE qvac_grid_libtorch_runtime") !=
                    std::string::npos,
            "rank-worker executable is not linked to the runtime");

    const std::string runner_source_path = QVAC_GRID_MODEL_RUNNER_SOURCE;
    const auto runner_slash = runner_source_path.rfind('/');
    require(runner_slash != std::string::npos, "model runner path has no slash");
    const std::string executor_dir =
        runner_source_path.substr(0, runner_slash + 1);
    std::ifstream deepseek_rank_input(
        executor_dir + "../models/deepseek_v4/deepseek_v4_rank_worker.cpp");
    require(deepseek_rank_input.good(),
            "could not open deepseek_v4_rank_worker.cpp");
    const std::string deepseek_rank_source(
        (std::istreambuf_iterator<char>(deepseek_rank_input)),
        std::istreambuf_iterator<char>());
    const std::string runner_header_path = QVAC_GRID_MODEL_RUNNER_HEADER;
    const auto header_slash = runner_header_path.rfind('/');
    require(header_slash != std::string::npos, "model runner header has no slash");
    std::ifstream adapter_input(runner_header_path.substr(0, header_slash + 1) +
                                "../models/deepseek_v4/deepseek_v4_executable_model.h");
    require(adapter_input.good(), "could not open deepseek_v4_executable_model.h");
    const std::string adapter_source(
        (std::istreambuf_iterator<char>(adapter_input)),
        std::istreambuf_iterator<char>());
    std::ifstream deepseek_worker_input(executor_dir + "../models/deepseek_v4/deepseek_v4_tp_model_worker.cpp");
    require(deepseek_worker_input.good(), "could not open deepseek_v4_tp_model_worker.cpp");
    const std::string deepseek_worker_source(
        (std::istreambuf_iterator<char>(deepseek_worker_input)),
        std::istreambuf_iterator<char>());
    std::ifstream cache_input(executor_dir + "../models/deepseek_v4/deepseek_v4_request_cache.cpp");
    require(cache_input.good(), "could not open deepseek_v4_request_cache.cpp");
    const std::string cache_source(
        (std::istreambuf_iterator<char>(cache_input)),
        std::istreambuf_iterator<char>());
    // DeepSeek V4's ModelRunner builds and owns graphs (init_cuda_graphs);
    // its adapter owns the cache. The runner is the generic one, with no
    // DeepSeek mode; its TP model worker supplies the decode bucket inputs;
    // its pool takes every location from the prefix cache.
    require(adapter_source.find("std::unique_ptr<DeepseekGraphOwner> graphs_") ==
                    std::string::npos &&
                deepseek_worker_source.find("runner_->init_cuda_graphs(") !=
                    std::string::npos &&
                runner_header_source.find("deepseek") == std::string::npos &&
                runner_source.find("deepseek") == std::string::npos &&
                deepseek_worker_source.find("decode.capture_bucket") !=
                    std::string::npos &&
                deepseek_rank_source.find("DeepseekV4CudaGraphRunner") ==
                    std::string::npos &&
                deepseek_worker_source.find("std::make_unique<CudaGraphRunner>") ==
                    std::string::npos &&
                runner_source.find("std::make_unique<CudaGraphBucket>") !=
                    std::string::npos &&
                deepseek_worker_source.find("DeepseekGraphOwner") == std::string::npos &&
                cache_source.find("assign_locations") != std::string::npos &&
                cache_source.find("retain_prefix") == std::string::npos,
            "DeepSeek graph owner changed, or its pool allocates KV again");
    // Families return workers; the shared entry owns the process and loop.
    require(deepseek_rank_source.find("run_scheduler_process(") ==
                    std::string::npos &&
                deepseek_rank_source.find(
                    "std::make_unique<SchedulerLoop>") ==
                    std::string::npos &&
                deepseek_rank_source.find(
                    "std::make_unique<DeepseekV4TpModelWorker>") !=
                    std::string::npos &&
                deepseek_rank_source.find("cpu_consensus") ==
                    std::string::npos &&
                deepseek_rank_source.find("PlanAck") == std::string::npos &&
                deepseek_worker_source.find("rounds take no riders") ==
                    std::string::npos &&
                batch_source.find("rider ? nullptr : runtime.constraint.get()") !=
                    std::string::npos &&
                batch_source.find("worker_->sync_kv_mapping(") !=
                    std::string::npos,
            "DeepSeek does not run entirely on the shared scheduler loop, or "
            "rejects its deferred-release riders");

    std::cout << "component=qwen_runtime_topology\n"
              << "zeromq_payloads=true\n"
              << "shared_empty_step_queue=true\n"
              << "exec_spawn_isolation=true\n"
              << "fork_only_workers=false\n"
              << "rank_owned_nccl_bootstrap=true\n"
              << "endpoints_before_spawn=true\n"
              << "contexts_after_spawn=true\n"
              << "per_follower_control=true\n"
              << "single_output_reader=true\n"
              << "plan_result_consensus=true\n"
              << "authoritative_request_metrics=true\n"
              << "model_runner_graph_ownership=true\n"
              << "authoritative_graph_metrics=true\n";
    std::cout << "batched_speculative_mtp=true\n"
              << "gpu_speculative_acceptance=true\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
