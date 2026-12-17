#include "qvac_grid/scheduler/scheduler_ipc.h"

#ifndef MSGPACK_NO_BOOST
#define MSGPACK_NO_BOOST
#endif
#include <msgpack.hpp>
#include <zmq.h>

#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <variant>
#include <vector>

namespace ipc = qvac_grid::scheduler_ipc;

namespace {

using namespace std::chrono_literals;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

template <typename Exception, typename Function>
void require_throws(Function &&function, const char *message) {
  try {
    function();
  } catch (const Exception &) {
    return;
  }
  throw std::runtime_error(message);
}

void write_signal(int descriptor) {
  const char value = 'x';
  ssize_t result;
  do {
    result = ::write(descriptor, &value, sizeof(value));
  } while (result < 0 && errno == EINTR);
  if (result != sizeof(value))
    throw std::runtime_error("signal write failed");
}

void read_signal(int descriptor) {
  char value = '\0';
  ssize_t result;
  do {
    result = ::read(descriptor, &value, sizeof(value));
  } while (result < 0 && errno == EINTR);
  if (result != sizeof(value) || value != 'x') {
    throw std::runtime_error("signal read failed");
  }
}

template <typename Type>
Type receive_as(ipc::Socket &socket, std::chrono::milliseconds timeout,
                const char *message) {
  require(socket.poll(timeout), message);
  ipc::Message value;
  try {
    value = socket.receive();
  } catch (const std::exception &error) {
    throw std::runtime_error(std::string(message) + ": " + error.what());
  }
  require(std::holds_alternative<Type>(value), message);
  return std::get<Type>(std::move(value));
}

ipc::TokenizedGenerateReqInput sample_request() {
  ipc::TokenizedGenerateReqInput request;
  request.request_id = "request-17";
  request.routed_dp_rank = 3;
  request.bootstrap_room = -7;
  request.prompt_token_ids = {11, 22, 33, 44};
  request.sampling.max_new_tokens = 19;
  request.sampling.min_new_tokens = 2;
  request.sampling.ignore_eos = true;
  request.sampling.temperature = 0.75;
  request.sampling.top_k = 17;
  request.sampling.top_p = 0.9;
  request.sampling.min_p = 0.05;
  request.sampling.repetition_penalty = 1.125;
  request.sampling.stop_token_ids = {2, 7};
  request.sampling.stop_strs = {"</s>", "\nUser:"};
  request.sampling.stop_str_max_len = 3;
  request.sampling.stop_regex_strs = {"[0-9]{2,4}", "done$"};
  request.sampling.stop_regex_max_len = 5;
  request.sampling.seed = 123456789;
  request.priority = -4;
  request.routing_key = "tenant-a";
  request.cacheable = false;
  request.stream = true;
  request.logprob_start_len = 1;
  return request;
}

ipc::AllreduceIpcHandles sample_allreduce_handles() {
  ipc::AllreduceIpcHandles handles;
  handles.rank = 1;
  handles.world_size = 2;
  handles.max_tokens = 128;
  handles.hidden_size = 2560;
  handles.allocation_sizes = {1310720, 2048, 3932160};
  handles.handles = {std::vector<std::byte>(ipc::kCudaIpcMemHandleBytes,
                                            static_cast<std::byte>(0x11)),
                     std::vector<std::byte>(ipc::kCudaIpcMemHandleBytes,
                                            static_cast<std::byte>(0x22)),
                     std::vector<std::byte>(ipc::kCudaIpcMemHandleBytes,
                                            static_cast<std::byte>(0x33))};
  handles.available = true;
  return handles;
}

ipc::BatchTokenizedGenerateReqInput sample_batch() {
  auto first = sample_request(), second = first;
  second.request_id = "request-18";
  second.prompt_token_ids = {55, 66};
  second.sampling.temperature = 0.0;
  return {{first, second}};
}

// One iteration as rank 0 broadcasts it: received requests, a client abort,
// the timeout abort rank 0 decided, and the shutdown.
ipc::SchedulerStep sample_step() {
  return {43,
          {sample_request(), sample_batch(), ipc::AbortReq{"request-17", false},
           ipc::AbortReq{"request-18", false, "Request waiting timeout reached."},
           ipc::FlushCacheReqInput{"flush-7", 0.0}, ipc::Shutdown{"smoke complete"}}};
}

ipc::BatchTokenIDOutput incremental_output() {
  ipc::BatchTokenIDOutput output;
  output.request_ids = {"request-17"};
  output.output_token_ids = {{101, 102}};
  output.output_logprobs = {{{101, -0.25, {101, 55}, {-0.25, -1.5}},
                             {102, -0.5, {102}, {-0.5}}}};
  // Prompt logprobs from position 1: the first entry has none.
  output.input_logprobs = {{{22, std::nullopt, {}, {}},
                            {33, -1.25, {33, 9}, {-1.25, -2.5}},
                            {44, -0.75, {44, 9}, {-0.75, -3.0}}}};
  output.finish_reasons = {std::nullopt};
  output.metrics = {{4, 2, 3, 0.001, 0.002, 0.003, 0.003, 0.006}};
  output.metrics[0].retraction_count = 7;
  output.metrics[0].cached_tokens_device = 1;
  output.metrics[0].cached_tokens_host = 1;
  output.metrics[0].cached_tokens_storage = 1;
  output.metrics[0].storage_backend = "HiCacheFile";
  output.metrics[0].request_slot = 3;
  output.metrics[0].request_generation = 9;
  output.metrics[0].recurrent_state_slot = 2;
  output.metrics[0].spec_verify_ct = 5;
  output.metrics[0].spec_num_correct_drafts = 7;
  output.metrics[0].spec_num_proposed_drafts = 15;
  output.metrics[0].spec_correct_drafts_histogram = {1, 2, 1, 1};
  output.plan_epoch = 42;
  output.plan_digest = "plan-sha256:feedface";
  output.result_digest = "result-sha256:incremental";
  output.runtime_metrics.scheduler_epochs = 42;
  output.runtime_metrics.max_batch_size = 2;
  output.runtime_metrics.mixed_batch_size = 2;
  output.runtime_metrics.batch_size_histogram = {0, 0, 42};
  output.runtime_metrics.timed_decode_tokens = 80;
  output.runtime_metrics.decode_tokens_batch_ge_2 = 75;
  output.runtime_metrics.prefill_forward_calls = 2;
  output.runtime_metrics.prefill_rows = 3;
  output.runtime_metrics.prefill_input_tokens = 192;
  output.runtime_metrics.prefill_rows_in_packed_calls = 2;
  output.runtime_metrics.max_prefill_batch_size = 2;
  output.runtime_metrics.mixed_epochs = 4;
  output.runtime_metrics.mixed_prefill_rows = 5;
  output.runtime_metrics.mixed_decode_rows = 7;
  output.runtime_metrics.preemption_count = 3;
  output.runtime_metrics.forward_mode = qvac_grid::ForwardMode::MIXED;
  output.runtime_metrics.request_pool_capacity = 16;
  output.runtime_metrics.request_pool_available = 14;
  output.runtime_metrics.request_mapping_entries = 6;
  output.runtime_metrics.request_mapping_cleared = false;
  output.runtime_metrics.kv_page_size = 64;
  output.runtime_metrics.kv_page_count = 512;
  output.runtime_metrics.kv_available_pages = 500;
  output.runtime_metrics.kv_page_table_entries = 12;
  output.runtime_metrics.kv_page_table_cleared = false;
  output.runtime_metrics.mamba_state_capacity = 16;
  output.runtime_metrics.mamba_state_available = 14;
  output.runtime_metrics.mamba_state_cleared = false;
  output.runtime_metrics.radix_cached_tokens = 128;
  output.runtime_metrics.radix_snapshot_count = 2;
  output.runtime_metrics.radix_splits = 3;
  output.runtime_metrics.radix_evictions = 1;
  output.runtime_metrics.radix_lock_count = 0;
  output.runtime_metrics.radix_locks_cleared = true;
  output.runtime_metrics.request_slots_high_watermark = 2;
  output.runtime_metrics.kv_pages_high_watermark = 12;
  output.runtime_metrics.kv_tokens_high_watermark = 768;
  output.runtime_metrics.recurrent_slots_high_watermark = 2;
  output.runtime_metrics.radix_locks_high_watermark = 1;
  output.runtime_metrics.radix_snapshots_high_watermark = 2;
  output.runtime_metrics.scheduling_seconds = 0.0005;
  output.runtime_metrics.model_seconds = 0.002;
  output.runtime_metrics.cuda_graph_used = true;
  output.runtime_metrics.cuda_graph_used_this_epoch = true;
  output.runtime_metrics.cuda_graph_captured_this_epoch = true;
  output.runtime_metrics.cuda_graph_nodes = 731;
  output.runtime_metrics.cuda_graph_capture_count = 1;
  output.runtime_metrics.cuda_graph_replay_count = 7;
  output.runtime_metrics.concurrent_batch_cuda_graph_used = false;
  return output;
}

ipc::BatchTokenIDOutput final_output() {
  ipc::BatchTokenIDOutput output;
  output.request_ids = {"request-17"};
  output.output_token_ids = {{103}};
  output.output_logprobs = {{{103, -0.125, {103}, {-0.125}}}};
  output.finish_reasons = {ipc::FinishReason{ipc::FinishReasonKind::Stop, std::nullopt,
                                             "stop string reached", "\nUser:"}};
  output.metrics = {{4, 3, 3, 0.001, 0.002, 0.006, 0.003, 0.010}};
  output.metrics[0].retraction_count = 7;
  output.metrics[0].request_slot = 3;
  output.metrics[0].request_generation = 9;
  output.metrics[0].recurrent_state_slot = 2;
  output.plan_epoch = 42;
  output.plan_digest = "plan-sha256:feedface";
  output.result_digest = "result-sha256:final";
  output.runtime_metrics = incremental_output().runtime_metrics;
  output.runtime_metrics.forward_mode = qvac_grid::ForwardMode::DECODE;
  output.runtime_metrics.request_pool_available = 16;
  output.runtime_metrics.request_mapping_entries = 0;
  output.runtime_metrics.request_mapping_cleared = true;
  output.runtime_metrics.kv_page_table_entries = 0;
  output.runtime_metrics.kv_page_table_cleared = true;
  output.runtime_metrics.mamba_state_available = 14;
  output.runtime_metrics.mamba_state_cleared = true;
  return output;
}

std::vector<std::byte> unsupported_version_frame() {
  msgpack::sbuffer buffer;
  msgpack::packer<msgpack::sbuffer> packer(buffer);
  packer.pack_map(3);
  packer.pack(std::string("schema_version"));
  packer.pack(ipc::kSchemaVersion + 1);
  packer.pack(std::string("kind"));
  packer.pack(std::string("Shutdown"));
  packer.pack(std::string("payload"));
  packer.pack_map(1);
  packer.pack(std::string("reason"));
  packer.pack(std::string("future"));
  const auto *begin = reinterpret_cast<const std::byte *>(buffer.data());
  return {begin, begin + buffer.size()};
}

std::vector<std::byte> unknown_field_frame() {
  msgpack::sbuffer buffer;
  msgpack::packer<msgpack::sbuffer> packer(buffer);
  packer.pack_map(3);
  packer.pack(std::string("schema_version"));
  packer.pack(ipc::kSchemaVersion);
  packer.pack(std::string("kind"));
  packer.pack(std::string("Shutdown"));
  packer.pack(std::string("payload"));
  packer.pack_map(2);
  packer.pack(std::string("reason"));
  packer.pack(std::string("done"));
  packer.pack(std::string("unexpected"));
  packer.pack(true);
  const auto *begin = reinterpret_cast<const std::byte *>(buffer.data());
  return {begin, begin + buffer.size()};
}

int child_main(int start_descriptor, const std::string &ingress_endpoint,
               const std::string &output_endpoint,
               const std::string &rank_control_endpoint,
               const std::string &rank_ack_endpoint) {
  try {
    read_signal(start_descriptor);
    ::close(start_descriptor);

    ipc::Context context;
    ipc::Socket ingress(context, ipc::SocketType::Pull);
    ipc::Socket output(context, ipc::SocketType::Push);
    ipc::Socket rank_control(context, ipc::SocketType::Pull);
    ipc::Socket rank_ack(context, ipc::SocketType::Push);
    ingress.connect(ingress_endpoint);
    output.connect(output_endpoint);
    rank_control.connect(rank_control_endpoint);
    rank_ack.connect(rank_ack_endpoint);

    output.send(ipc::Ready{"scheduler-1", static_cast<std::int64_t>(::getpid()),
                           1, 1, false, 42, "plan-sha256:feedface", true,
                           128, 64, 1024, 96, 0.824, 8192, "dsv4",
                           "flashinfer_mxfp4", "fp8_e4m3"});

    const auto request = receive_as<ipc::TokenizedGenerateReqInput>(
        ingress, 3s, "child did not receive generate request");
    require(request == sample_request(), "generate request changed in transit");
    output.send(incremental_output());
    output.send(final_output());
    const auto batch = receive_as<ipc::BatchTokenizedGenerateReqInput>(
        ingress, 3s, "child did not receive batch as one frame");
    require(batch == sample_batch(), "batch order or row settings changed");
    output.send(batch);

    const auto scheduler_step = receive_as<ipc::SchedulerStep>(
        rank_control, 3s, "rank 1 did not receive the scheduler step");
    require(scheduler_step == sample_step(),
            "scheduler step inputs or their order changed in transit");
    rank_ack.send(ipc::RankConsensus{1, 1, 2, "", true});
    rank_ack.send(ipc::RankConsensus{1, 2, 0, "sha256:lockstep43", true});

    const auto abort = receive_as<ipc::AbortReq>(
        ingress, 3s, "child did not receive abort request");
    require(abort == ipc::AbortReq{"request-17", false},
            "abort request changed in transit");
    output.send(ipc::WorkerError{"request-17", "request cancelled", false, 42,
                                 "plan-sha256:feedface"});

    const auto shutdown = receive_as<ipc::Shutdown>(
        ingress, 3s, "child did not receive shutdown request");
    require(shutdown.reason == "smoke complete",
            "shutdown request changed in transit");
    output.send(ipc::Shutdown{"scheduler stopped"});
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "child: " << error.what() << '\n';
    return 20;
  }
}

void require_socket_defaults(const ipc::Socket &socket, int high_water_option) {
  int value = -1;
  std::size_t size = sizeof(value);
  require(zmq_getsockopt(socket.native_handle(), ZMQ_LINGER, &value, &size) ==
                  0 &&
              value == 0,
          "LINGER must be zero");
  value = -1;
  size = sizeof(value);
  require(zmq_getsockopt(socket.native_handle(), high_water_option, &value,
                         &size) == 0 &&
              value == 0,
          "socket high-water mark must be unlimited");
}

void wait_bounded(pid_t child) {
  const auto deadline = std::chrono::steady_clock::now() + 4s;
  int status = 0;
  while (std::chrono::steady_clock::now() < deadline) {
    const pid_t result = ::waitpid(child, &status, WNOHANG);
    if (result == child) {
      require(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "child process failed");
      return;
    }
    require(result == 0 || (result < 0 && errno == EINTR), "waitpid failed");
    std::this_thread::sleep_for(10ms);
  }
  (void)::kill(child, SIGKILL);
  (void)::waitpid(child, &status, 0);
  throw std::runtime_error("child teardown exceeded the deadline");
}

} // namespace

int main() {
  pid_t child = -1;
  try {
    try {
      const ipc::Message value = incremental_output();
      require(ipc::decode(ipc::encode(value)) == value,
              "typed runtime output round-trip changed");
      // A request the scheduler refused: FINISH_ABORT with HTTP 400.
      ipc::BatchTokenIDOutput refused = final_output();
      refused.output_token_ids = {{}};
      refused.output_logprobs = {{}};
      refused.finish_reasons = {ipc::FinishReason{
          ipc::FinishReasonKind::Abort, std::nullopt, "Failed to compile json grammar: x",
          std::nullopt, 400}};
      const ipc::Message refused_value = refused;
      require(ipc::decode(ipc::encode(refused_value)) == refused_value,
              "an abort's status code did not round-trip");
      refused.finish_reasons = {ipc::FinishReason{
          ipc::FinishReasonKind::Abort, std::nullopt, "Grammar accept_token failed: invalid token",
          std::nullopt, 500, "InternalServerError"}};
      const ipc::Message grammar_failure = refused;
      require(ipc::decode(ipc::encode(grammar_failure)) == grammar_failure,
              "a grammar abort's status and error type did not round-trip");
      // FlushCacheReqInput / FlushCacheReqOutput.
      const ipc::Message flush = ipc::FlushCacheReqInput{"flush-7", 2.5};
      require(ipc::decode(ipc::encode(flush)) == flush, "a flush request did not round-trip");
      const ipc::Message flushed =
          ipc::FlushCacheReqOutput{"flush-7", false, "Timed out waiting for idle state."};
      require(ipc::decode(ipc::encode(flushed)) == flushed, "a flush reply did not round-trip");
      bool rejected = false;
      try {
        (void)ipc::encode(ipc::FlushCacheReqInput{"flush-8", -1.0});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "a negative flush timeout was accepted");
      qvac_grid::AddExternalCorpusReqInput corpus;
      corpus.request_id = "corpus-1"; corpus.corpus_id = "named";
      corpus.token_chunks = std::vector<qvac_grid::NgramTokens>{{1, 2, INT32_MIN, INT32_MAX}, {}, {7}};
      const std::vector<ipc::Message> corpus_messages{
          qvac_grid::ExternalCorpusReqInput{corpus},
          qvac_grid::ExternalCorpusReqInput{qvac_grid::RemoveExternalCorpusReqInput{"named", "corpus-2"}},
          qvac_grid::ExternalCorpusReqInput{qvac_grid::ListExternalCorporaReqInput{"corpus-3"}},
          qvac_grid::ExternalCorpusReqOutput{qvac_grid::AddExternalCorpusReqOutput{true, "named", "loaded", 5, "corpus-1"}},
          qvac_grid::ExternalCorpusReqOutput{qvac_grid::RemoveExternalCorpusReqOutput{false, "missing", "corpus-2"}},
          qvac_grid::ExternalCorpusReqOutput{qvac_grid::ListExternalCorporaReqOutput{true, {{"named", 5}, {"other", 4096}}, "", "corpus-3"}}};
      ipc::SchedulerStep controls{44, {}};
      for (const auto& message : corpus_messages) {
        require(ipc::decode(ipc::encode(message)) == message, "external corpus control did not round-trip");
        if (const auto* input = std::get_if<qvac_grid::ExternalCorpusReqInput>(&message)) controls.inputs.push_back(*input);
      }
      require(ipc::decode(ipc::encode(controls)) == ipc::Message(controls), "external corpus scheduler broadcast did not round-trip");
      // HiCacheStorageReqInput / HiCacheStorageReqOutput (attach, detach, clear).
      const std::vector<ipc::Message> storage_messages{
          qvac_grid::HiCacheStorageReqInput{"storage-1", qvac_grid::AttachHiCacheStorageReqInput{
              "file", std::string("{\"file_storage_path\": \"/data\"}"), std::string("timeout"), std::nullopt}},
          qvac_grid::HiCacheStorageReqInput{"storage-2", qvac_grid::AttachHiCacheStorageReqInput{"file", {}, {}, {}}},
          qvac_grid::HiCacheStorageReqInput{"storage-3", qvac_grid::DetachHiCacheStorageReqInput{}},
          qvac_grid::HiCacheStorageReqInput{"storage-4", qvac_grid::ClearHiCacheReqInput{}},
          qvac_grid::HiCacheStorageReqOutput{"storage-1", true, "Attached HiCache storage backend successfully."},
          qvac_grid::HiCacheStorageReqOutput{"storage-3", false, ""}};
      ipc::SchedulerStep storage_controls{45, {}};
      for (const auto& message : storage_messages) {
        require(ipc::decode(ipc::encode(message)) == message, "HiCache storage control did not round-trip");
        if (const auto* input = std::get_if<qvac_grid::HiCacheStorageReqInput>(&message))
          storage_controls.inputs.push_back(*input);
      }
      require(ipc::decode(ipc::encode(storage_controls)) == ipc::Message(storage_controls),
              "HiCache storage scheduler broadcast did not round-trip");
      corpus.documents = std::vector<std::string>{"not tokenized"};
      rejected = false;
      try { (void)ipc::encode(qvac_grid::ExternalCorpusReqInput{corpus}); }
      catch (const std::invalid_argument&) { rejected = true; }
      require(rejected, "untokenized external corpus reached scheduler transport");
    } catch (const std::exception &error) {
      throw std::runtime_error(std::string("typed output round-trip: ") +
                               error.what());
    }
    const auto teardown_start = std::chrono::steady_clock::now();
    std::filesystem::path ingress_path;
    std::filesystem::path output_path;
    std::filesystem::path rank_control_path;
    std::filesystem::path rank_ack_path;
    {
      ipc::IpcEndpoint ingress_endpoint =
          ipc::IpcEndpoint::unique("qvac-grid-ingress-smoke");
      ipc::IpcEndpoint output_endpoint =
          ipc::IpcEndpoint::unique("qvac-grid-output-smoke");
      ipc::IpcEndpoint rank_control_endpoint =
          ipc::IpcEndpoint::unique("qvac-grid-rank-control-smoke");
      ipc::IpcEndpoint rank_ack_endpoint =
          ipc::IpcEndpoint::unique("qvac-grid-rank-ack-smoke");
      ingress_path = ingress_endpoint.path();
      output_path = output_endpoint.path();
      rank_control_path = rank_control_endpoint.path();
      rank_ack_path = rank_ack_endpoint.path();

      int start_pipe[2];
      require(::pipe(start_pipe) == 0, "pipe creation failed");
      child = ::fork();
      require(child >= 0, "fork failed");
      if (child == 0) {
        ::close(start_pipe[1]);
        const int result = child_main(
            start_pipe[0], ingress_endpoint.endpoint(),
            output_endpoint.endpoint(), rank_control_endpoint.endpoint(),
            rank_ack_endpoint.endpoint());
        ::_exit(result);
      }
      ::close(start_pipe[0]);

      {
        ipc::Context context;
        ipc::Socket ingress(context, ipc::SocketType::Push);
        ipc::Socket output(context, ipc::SocketType::Pull);
        ipc::Socket rank_control(context, ipc::SocketType::Push);
        ipc::Socket rank_ack(context, ipc::SocketType::Pull);
        ingress.bind(ingress_endpoint.endpoint());
        output.bind(output_endpoint.endpoint());
        rank_control.bind(rank_control_endpoint.endpoint());
        rank_ack.bind(rank_ack_endpoint.endpoint());
        require_socket_defaults(ingress, ZMQ_SNDHWM);
        require_socket_defaults(output, ZMQ_RCVHWM);
        require_socket_defaults(rank_control, ZMQ_SNDHWM);
        require_socket_defaults(rank_ack, ZMQ_RCVHWM);

        require(!output.try_receive().has_value(),
                "nonblocking receive must report an empty queue");
        require(!output.poll(0ms),
                "zero-time polling must report an empty queue");
        write_signal(start_pipe[1]);
        ::close(start_pipe[1]);

        const auto ready = receive_as<ipc::Ready>(
            output, 3s, "parent did not receive startup readiness");
        require(ready.worker_id == "scheduler-1" && ready.process_id == child &&
                    ready.rank == 1 && ready.device == 1 &&
                    !ready.python_runtime_mapped && ready.plan_epoch == 42 &&
                    ready.plan_digest == "plan-sha256:feedface" &&
                    ready.supports_input_logprobs &&
                    ready.request_pool_capacity == 128 &&
                    ready.kv_page_size == 64 && ready.kv_page_count == 1024 &&
                    ready.recurrent_state_capacity == 96 &&
                    ready.mem_fraction_static == 0.824 &&
                    ready.chunked_prefill_size == 8192 &&
                    ready.attention_backend == "dsv4" &&
                    ready.moe_runner_backend == "flashinfer_mxfp4" &&
                    ready.kv_cache_dtype == "fp8_e4m3",
                "readiness payload changed in transit");

        ingress.send(sample_request());
        const auto first = receive_as<ipc::BatchTokenIDOutput>(
            output, 3s, "parent did not receive incremental output");
        const auto second = receive_as<ipc::BatchTokenIDOutput>(
            output, 3s, "parent did not receive final output");
        require(first == incremental_output() && second == final_output(),
                "output frame boundaries or payloads changed");

        ingress.send(sample_batch());
        const auto batch = receive_as<ipc::BatchTokenizedGenerateReqInput>(
            output, 3s, "parent did not receive complete batch");
        require(batch == sample_batch(), "batch frame round-trip failed");
        rank_control.send(sample_step());
        const auto count = receive_as<ipc::RankConsensus>(
            rank_ack, 3s, "rank 0 did not receive the consensus count");
        require(count == ipc::RankConsensus{1, 1, 2, "", true},
                "consensus count changed in transit");
        const auto digest = receive_as<ipc::RankConsensus>(
            rank_ack, 3s, "rank 0 did not receive the consensus digest");
        require(digest == ipc::RankConsensus{1, 2, 0, "sha256:lockstep43", true},
                "consensus digest changed in transit");

        ingress.send(ipc::AbortReq{"request-17", false});
        const auto worker_error = receive_as<ipc::WorkerError>(
            output, 3s, "parent did not receive worker error");
        require(worker_error == ipc::WorkerError{"request-17",
                                                 "request cancelled", false, 42,
                                                 "plan-sha256:feedface"},
                "worker error changed in transit");

        ingress.send(ipc::Shutdown{"smoke complete"});
        const auto shutdown = receive_as<ipc::Shutdown>(
            output, 3s, "parent did not receive shutdown acknowledgement");
        require(shutdown.reason == "scheduler stopped",
                "shutdown acknowledgement changed in transit");
      }

      wait_bounded(child);
      child = -1;

      const ipc::Message request = sample_request();
      require(ipc::decode(ipc::encode(request)) == request,
              "MessagePack request round-trip failed");
      const ipc::Message batch = sample_batch();
      require(ipc::decode(ipc::encode(batch)) == batch,
              "MessagePack batch round-trip failed");
      require_throws<std::invalid_argument>([] {
        (void)ipc::encode(ipc::BatchTokenizedGenerateReqInput{});
      }, "empty batch must be rejected");
      require_throws<std::invalid_argument>([] {
        auto batch = sample_batch();
        batch.batch[1].request_id = batch.batch[0].request_id;
        (void)ipc::encode(batch);
      }, "duplicate batch IDs must be rejected before publication");
      require_throws<std::invalid_argument>([] {
        auto batch = sample_batch();
        batch.batch[1].prompt_token_ids.clear();
        (void)ipc::encode(batch);
      }, "invalid later batch row must reject the complete frame");
      const ipc::Message ipc_handles = sample_allreduce_handles();
      require(ipc::decode(ipc::encode(ipc_handles)) == ipc_handles,
              "CUDA IPC handle round-trip failed");
      {
        auto symmetric = sample_allreduce_handles();
        symmetric.allocation_sizes = {2097152, 65536, 3997696};
        symmetric.handles.clear();
        const ipc::Message symmetric_message = symmetric;
        require(ipc::decode(ipc::encode(symmetric_message)) ==
                    symmetric_message,
                "symmetric CUDA VMM rendezvous round-trip failed");
      }
      const ipc::Message ipc_status = ipc::AllreduceIpcStatus{
          0, 4, ipc::AllreduceIpcPhase::Quiesced, true, ""};
      require(ipc::decode(ipc::encode(ipc_status)) == ipc_status,
              "CUDA IPC status round-trip failed");
      auto greedy = sample_request();
      greedy.sampling.temperature = 0.0;
      greedy.sampling.top_p = 1.0;
      const ipc::Message greedy_request = greedy;
      require(ipc::decode(ipc::encode(greedy_request)) == greedy_request,
              "integral-valued sampling round-trip failed");
      require_throws<ipc::ProtocolError>(
          []() {
            const std::vector<std::byte> malformed = {
                static_cast<std::byte>(0xc1)};
            (void)ipc::decode(malformed);
          },
          "malformed MessagePack must be rejected");
      require_throws<ipc::ProtocolError>(
          []() { (void)ipc::decode(unsupported_version_frame()); },
          "unsupported schema versions must be rejected");
      require_throws<ipc::ProtocolError>(
          []() { (void)ipc::decode(unknown_field_frame()); },
          "unknown schema fields must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            auto request = sample_request();
            request.sampling.min_new_tokens =
                request.sampling.max_new_tokens + 1;
            (void)ipc::encode(request);
          },
          "semantically invalid requests must be rejected before send");
      require_throws<std::invalid_argument>(
          []() {
            auto output = incremental_output();
            output.metrics[0].request_generation = 0;
            (void)ipc::encode(output);
          },
          "partial request ownership metrics must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            auto output = incremental_output();
            output.runtime_metrics.request_mapping_cleared = true;
            (void)ipc::encode(output);
          },
          "cleanup flags must match authoritative observations");
      require_throws<std::invalid_argument>(
          []() {
            auto output = incremental_output();
            output.runtime_metrics.decode_tokens_batch_ge_2 =
                output.runtime_metrics.timed_decode_tokens + 1;
            (void)ipc::encode(output);
          },
          "batched decode tokens must be bounded by total timed decode tokens");
      require_throws<std::invalid_argument>(
          []() {
            auto output = incremental_output();
            output.runtime_metrics.prefill_rows_in_packed_calls =
                output.runtime_metrics.prefill_rows + 1;
            (void)ipc::encode(output);
          },
          "packed prefill rows must be bounded by total prefill rows");
      require_throws<std::invalid_argument>(
          []() {
            auto output = incremental_output();
            output.runtime_metrics.cuda_graph_capture_count = 0;
            (void)ipc::encode(output);
          },
          "graph metrics must enforce bucket capture counters");
      {
        // Graphs captured at startup, before their first replay.
        auto output = incremental_output();
        output.runtime_metrics.cuda_graph_capture_count = 4;
        output.runtime_metrics.cuda_graph_replay_count = 0;
        output.runtime_metrics.cuda_graph_nodes = 0;
        output.runtime_metrics.cuda_graph_used = false;
        output.runtime_metrics.cuda_graph_used_this_epoch = false;
        output.runtime_metrics.cuda_graph_captured_this_epoch = false;
        output.runtime_metrics.concurrent_batch_cuda_graph_used = false;
        (void)ipc::encode(output);
      }
      {
        auto output = incremental_output();
        output.runtime_metrics.cuda_graph_capture_count = 2;
        output.runtime_metrics.cuda_graph_replay_count = 8;
        output.runtime_metrics.concurrent_batch_cuda_graph_used = true;
        const ipc::BatchTokenIDOutput decoded =
            std::get<ipc::BatchTokenIDOutput>(ipc::decode(ipc::encode(output)));
        require(decoded.runtime_metrics.concurrent_batch_cuda_graph_used &&
                    decoded.runtime_metrics.cuda_graph_capture_count == 2,
                "concurrent graph bucket metrics did not round-trip");
      }
      require_throws<std::invalid_argument>(
          []() {
            auto output = incremental_output();
            output.runtime_metrics.concurrent_batch_cuda_graph_used = true;
            output.runtime_metrics.cuda_graph_used_this_epoch = false;
            (void)ipc::encode(output);
          },
          "concurrent graph use without epoch replay must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            (void)ipc::encode(ipc::Ready{"bad-rank",
                                         static_cast<std::int64_t>(::getpid()),
                                         -1, 0, false, 0, ""});
          },
          "negative scheduler ranks must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            (void)ipc::encode(ipc::Ready{
                "bad-capacity", static_cast<std::int64_t>(::getpid()), 0, 0,
                false, 0, "", false, 1, 64, -1, 0});
          },
          "negative resolved pool capacities must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            (void)ipc::encode(ipc::SchedulerStep{1, {ipc::AbortReq{"", false}}});
          },
          "a step input is validated like the message it carries");
      require_throws<std::invalid_argument>(
          []() { (void)ipc::encode(ipc::RankConsensus{-1, 1, 0, "", true}); },
          "negative consensus ranks must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            auto handles = sample_allreduce_handles();
            handles.handles[0].pop_back();
            (void)ipc::encode(handles);
          },
          "truncated CUDA IPC handles must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            auto handles = sample_allreduce_handles();
            handles.handles.emplace_back(ipc::kCudaIpcMemHandleBytes,
                                         static_cast<std::byte>(0x44));
            (void)ipc::encode(handles);
          },
          "extra CUDA IPC handles must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            auto handles = sample_allreduce_handles();
            handles.allocation_sizes[2] -= 16;
            (void)ipc::encode(handles);
          },
          "wrong CUDA IPC workspace sizes must be rejected");
      require_throws<std::invalid_argument>(
          []() {
            auto handles = sample_allreduce_handles();
            handles.allocation_sizes = {2097152, 65536, 3997697};
            handles.handles.clear();
            (void)ipc::encode(handles);
          },
          "unaligned symmetric CUDA VMM workspaces must be rejected");
    }

    require(!std::filesystem::exists(ingress_path) &&
                !std::filesystem::exists(output_path) &&
                !std::filesystem::exists(rank_control_path) &&
                !std::filesystem::exists(rank_ack_path),
            "IPC endpoint files were not cleaned up");
    const auto teardown_elapsed =
        std::chrono::steady_clock::now() - teardown_start;
    require(teardown_elapsed < 8s, "IPC teardown was not bounded");

    std::cout << "component=scheduler_ipc\n"
              << "forked_round_trip=true\n"
              << "message_boundaries=true\n"
              << "nonblocking_poll=true\n"
              << "rank_lockstep=true\n"
              << "plan_result_consensus=true\n"
              << "typed_runtime_metrics=true\n"
              << "strict_graph_metrics=true\n"
              << "authoritative_request_metrics=true\n"
              << "exact_radix_metrics=true\n"
              << "strict_schema=true\n"
              << "symmetric_vmm_schema=true\n"
              << "endpoint_cleanup=true\n"
              << "bounded_teardown=true\n";
    return 0;
  } catch (const std::exception &error) {
    if (child > 0) {
      (void)::kill(child, SIGKILL);
      (void)::waitpid(child, nullptr, 0);
    }
    std::cerr << error.what() << '\n';
    return 1;
  }
}
