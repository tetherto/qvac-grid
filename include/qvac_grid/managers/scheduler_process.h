#pragma once

#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/managers/ingress_activity.h"
#include "qvac_grid/managers/load_snapshot.h"
#include "qvac_grid/managers/mlp_sync_batch_info.h"

// One scheduler process per tensor-parallel rank. Rank 0 alone receives
// requests from the engine and sends outputs back, and decides request
// timeouts. Each iteration it broadcasts one SchedulerStep with what it
// received and the timeout aborts it decided, even when empty while requests
// are in flight. Every rank applies the same inputs and runs the same
// scheduling on its own copy. A rank's scheduler and model worker sit behind
// RankExecution; each model provides one through its rank-worker entry
// point.

#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <sys/types.h>

namespace qvac_grid {

struct FlashinferAllreduceRendezvous;
class CpuGroup;
class CustomCpuGroupFactory;

// The IPC endpoints between the engine and its scheduler processes.
struct SchedulerProcessEndpoints {
  // Fresh endpoints for an engine whose rank 0 has follower_count peers,
  // with custom_group_count reserved custom CPU groups.
  explicit SchedulerProcessEndpoints(std::size_t follower_count,
                                     std::size_t custom_group_count = 0);
  // A scheduler process's view of the endpoints its engine created.
  SchedulerProcessEndpoints(std::filesystem::path ingress_path,
                            std::filesystem::path output_path,
                            std::filesystem::path status_path,
                            std::filesystem::path acknowledgement_path,
                            std::vector<std::filesystem::path> follower_paths,
                            std::filesystem::path consensus_path,
                            std::vector<std::filesystem::path> consensus_reply_paths,
                            std::vector<std::filesystem::path> custom_group_paths = {},
                            std::vector<std::filesystem::path> custom_group_reply_paths = {});

  scheduler_ipc::IpcEndpoint ingress;
  scheduler_ipc::IpcEndpoint output;
  scheduler_ipc::IpcEndpoint status;
  scheduler_ipc::IpcEndpoint acknowledgement;
  std::vector<scheduler_ipc::IpcEndpoint> follower_controls;
  // The rank consensus checker's own group (rank_consensus_checker.h).
  scheduler_ipc::IpcEndpoint consensus;
  std::vector<scheduler_ipc::IpcEndpoint> consensus_replies;
  // Reserved custom CPU groups (CustomCpuGroupFactory): one gather endpoint
  // per group; replies are group-major, one per follower.
  std::vector<scheduler_ipc::IpcEndpoint> custom_groups;
  std::vector<scheduler_ipc::IpcEndpoint> custom_group_replies;
};

// The arguments every scheduler process takes: server arguments, IPC paths,
// rank and device.
struct SchedulerProcessArguments {
  ServerArgs server_args;
  std::filesystem::path ingress_path;
  std::filesystem::path output_path;
  std::filesystem::path status_path;
  std::filesystem::path acknowledgement_path;
  std::vector<std::filesystem::path> follower_control_paths;
  std::filesystem::path consensus_path;
  std::vector<std::filesystem::path> consensus_reply_paths;
  std::vector<std::filesystem::path> custom_group_paths;
  std::vector<std::filesystem::path> custom_group_reply_paths;
  int rank = -1;
  int world_size = -1;
  int device = -1;
  // The spawning server; the rank exits when it does (PR_SET_PDEATHSIG).
  pid_t parent_pid = -1;
  // > 1: this one process hosts every rank on its one CUDA device
  // (single-GPU pseudo tensor parallelism, e.g. DGX Spark). No NCCL.
  int local_ranks = 1;
  std::chrono::milliseconds consensus_timeout{0};
  // Bounds the startup rendezvous with rank 0 (the parent's own bound on
  // every rank reporting ready); consensus_timeout bounds serving exchanges.
  std::chrono::milliseconds startup_timeout{0};
  // Rank 0 creates the NCCL unique ID and returns it through bootstrap_fd;
  // the other ranks receive it as nccl_unique_id.
  std::string nccl_unique_id;
  int bootstrap_fd = -1;
  bool deterministic_inference = false;  // --enable-deterministic-inference
  // The shared Sampler's seed, the same on every rank (server_args
  // random_seed: the launcher draws one when --random-seed is not set), and
  // its resolved --sampling-backend.
  std::uint64_t random_seed = 0;
  SamplingBackend sampling_backend = SamplingBackend::kFlashInfer;
  // The server's scheduling arguments.
  ScheduleArguments schedule;
  int attn_dp_size = 1;
  bool enable_dp_attention_local_control_broadcast = false;
};

// Parses process topology and the serialized ServerArgs, once per rank.
[[nodiscard]] SchedulerProcessArguments
parse_scheduler_process_arguments(int argc, char *argv[]);

// The scheduler and model worker of one rank, driven by run_scheduler_process.
// Every rank receives the same calls in the same order.
class RankExecution {
public:
  struct StepResult {
    std::uint64_t epoch = 0;
    // Digest of the step's result, compared across ranks.
    std::string result_digest;
    // Output for the engine; empty when the step has nothing to report.
    std::optional<scheduler_ipc::BatchTokenIDOutput> output;
    // The any_shutting_down vote, obtained in the same MLP-sync as the batch.
    bool should_exit = false;
  };
  // Called once per epoch after scheduling and before the forward, with the
  // scheduled batch's digest; empty unless the rank consensus checker is
  // enabled.
  using PlanReady =
      std::function<void(std::uint64_t epoch, std::string_view plan_digest)>;

  virtual ~RankExecution() = default;
  [[nodiscard]] virtual LoadSnapshot get_loads() const { return {}; }
  virtual void start_scheduler_time_accounting() {}
  virtual void record_scheduler_active() {}
  virtual void record_scheduler_idle() {}
  // GrammarManager readiness intersection / timeout union across TP ranks.
  virtual void set_grammar_sync(std::function<void(std::vector<std::uint8_t>&)>) {}
  // Reserved custom CPU groups for background threads; set before
  // set_cpu_group, absent for a single rank.
  virtual void set_custom_cpu_groups(std::shared_ptr<CustomCpuGroupFactory>) {}
  // Every DP iteration (including local idle/shutdown) must enter the global
  // scheduler vote. Existing workers reject DP until they implement it.
  virtual void set_dp_attention(const ParallelTopology&, MLPSyncBatchInfo::Exchange) {
    throw std::invalid_argument("worker has no DP-attention scheduler integration");
  }
  // The HTTP server's requests on their way; set before set_dp_attention, null
  // on a host without the server.
  virtual void set_ingress_activity(std::shared_ptr<IngressActivity>) {}
  // The cache CPU group (the attention-TP CPU group under DP attention, the
  // whole TP group otherwise) and the world CPU group HiCache's host sizing
  // reduces over; the same group without DP.
  virtual void set_cpu_group(std::shared_ptr<CpuGroup> /*cache*/,
                             std::shared_ptr<CpuGroup> /*world*/) {}

  // False when the request ID is already in flight.
  [[nodiscard]] virtual bool
  submit(const scheduler_ipc::TokenizedGenerateReqInput &request) = 0;
  [[nodiscard]] virtual StepResult
  abort(const scheduler_ipc::AbortReq &request) = 0;
  [[nodiscard]] virtual StepResult
  execute_epoch(const scheduler_ipc::SchedulerStep &step,
                PlanReady plan_ready) = 0;
  [[nodiscard]] virtual std::size_t active_request_count() const noexcept = 0;
  // Full idleness includes background cache transfers, which keep ordinary
  // epochs running after the last request retires.
  [[nodiscard]] virtual bool is_fully_idle() const {
    return active_request_count() == 0;
  }
  // Rank 0 calls it each iteration and broadcasts the aborts with the step's
  // inputs.
  [[nodiscard]] virtual std::vector<scheduler_ipc::AbortReq>
  poll_timeout_aborts() const = 0;
  virtual void shutdown_collectives() = 0;
  // The rank's model worker computes prompt logprobs; reported in Ready.
  [[nodiscard]] virtual bool supports_input_logprobs() const noexcept { return false; }
  [[nodiscard]] virtual scheduler_ipc::PoolCapacities
  pool_capacities() const noexcept {
    return {};
  }
  // The launcher-level server arguments the rank resolved; reported in Ready.
  [[nodiscard]] virtual scheduler_ipc::RankResolvedArgs resolved_args() const { return {}; }
  // Resets the prefix cache and memory pools when fully idle (no request in
  // flight); false otherwise. Every rank runs it at the same point of the same
  // step.
  [[nodiscard]] virtual bool flush_cache() = 0;
  [[nodiscard]] virtual std::optional<ExternalCorpusReqOutput> handle_external_corpus(ExternalCorpusReqInput req) {
    return external_corpus_error(req, "Ngram speculative decoding is not enabled.");
  }
  [[nodiscard]] virtual std::vector<ExternalCorpusReqOutput> check_pending_corpus_load() { return {}; }
  // Attaches, detaches or clears the hierarchical cache storage. Every rank
  // runs it at the same point of the same step; each attention shard's leader
  // replies for its shard's cache.
  [[nodiscard]] virtual HiCacheStorageReqOutput handle_hicache_storage(const HiCacheStorageReqInput& req) {
    return {req.request_id, false, "Hierarchical cache is not enabled."};
  }
  [[nodiscard]] virtual bool has_pending_corpus_load() const noexcept { return false; }
};

// Builds this rank's execution once the process is set up. rendezvous
// exchanges FlashInfer all-reduce handles over the rank sockets.
using RankExecutionFactory = std::function<std::unique_ptr<RankExecution>(
    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous)>;

// Rank 0 creates the NCCL unique ID, the rank's environment is set, its
// execution is built, the rank consensus checker configured and the rank
// reported ready, and the scheduler loop runs until the engine shuts the ranks
// down. Returns the process exit status: 0 after a shutdown, 1 after a failure
// reported to the engine, 2 when the process could not be set up.
[[nodiscard]] int run_scheduler_process(SchedulerProcessArguments arguments,
                                        const RankExecutionFactory &make_execution) noexcept;

} // namespace qvac_grid
