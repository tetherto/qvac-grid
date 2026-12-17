#pragma once

#include "qvac_grid/managers/ingress_activity.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/managers/data_parallel_controller.h"

// Launches and supervises an engine's scheduler processes: launch, readiness
// wait and watchdog. Each rank is a fresh qvac_grid_rank_worker image
// spawned before the engine creates any CUDA or ZeroMQ state; rank 0
// creates the NCCL unique ID and returns it over a pipe, and the other ranks
// receive it on their command line. The engine sends requests through
// send() and receives rank 0's outputs on a dedicated dispatcher thread.
// Every rank is killed when the thread that spawned it exits
// (PR_SET_PDEATHSIG), so the group is created on a thread that lives as long
// as the server, and no rank outlives a server that is killed outright.

#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/distributed/parallel_config.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qvac_grid {

class SchedulerProcessGroup final {
public:
  struct Options {
    // The architecture the rank worker runs, from the model registry.
    std::string architecture;
    // One rank per device; a same-device group runs every rank in one
    // process (ParallelConfig::same_device_tp2_compatibility).
    ParallelConfig parallel_config;
    // The complete resolved server arguments, identical on every rank.
    ServerArgs server_args;
    bool deterministic_inference = false;
    // Passed to every rank: the shared Sampler's seed (drawn by the caller
    // when --random-seed is not set) and resolved --sampling-backend.
    std::uint64_t random_seed = 0;
    SamplingBackend sampling_backend = SamplingBackend::kFlashInfer;
    // The server's scheduling arguments, passed to every rank.
    ScheduleArguments schedule;
    std::chrono::milliseconds consensus_timeout{30000};
    std::chrono::milliseconds startup_timeout{120000};
    // Resolved --load-balance-method and local control broadcast; used when
    // parallel_config.attn_dp_size > 1.
    LoadBalanceMethod load_balance_method = LoadBalanceMethod::ROUND_ROBIN;
    bool enable_dp_attention_local_control_broadcast = false;
  };
  struct Callbacks {
    // One rank-0 output frame, on the dispatcher thread.
    std::function<void(scheduler_ipc::BatchTokenIDOutput)> output;
    // A rank failed or exited; every in-flight request fails with message.
    // The group then stops the ranks and raises SIGQUIT on this process,
    // whose handler is expected to end it.
    std::function<void(const std::string &message)> fail;
    // The dispatcher stopped; no further output arrives.
    std::function<void()> stop;
  };

  // Spawns every rank and returns once all of them reported ready. Throws,
  // after killing whatever it spawned, when a rank fails to start.
  SchedulerProcessGroup(Options options, Callbacks callbacks);
  ~SchedulerProcessGroup();

  SchedulerProcessGroup(const SchedulerProcessGroup &) = delete;
  SchedulerProcessGroup &operator=(const SchedulerProcessGroup &) = delete;

  // Sends one message to rank 0. Thread-safe.
  void send(const scheduler_ipc::Message &message);
  [[nodiscard]] bool shutting_down() const noexcept;
  // Asks the ranks to stop, then escalates to SIGTERM and SIGKILL.
  void shutdown() noexcept;

  // One snapshot per scheduler, in attention DP rank order (one without
  // attention DP).
  [[nodiscard]] std::vector<LoadSnapshot> get_loads() const;
  [[nodiscard]] std::shared_ptr<IngressActivity> ingress_activity() const;
  [[nodiscard]] std::size_t size() const noexcept;
  [[nodiscard]] std::vector<std::int64_t> process_ids() const;
  // Every rank's model worker computes prompt logprobs (Ready).
  [[nodiscard]] bool supports_input_logprobs() const noexcept;
  // The post-profile pool capacities every Ready message agreed on.
  [[nodiscard]] scheduler_ipc::PoolCapacities pool_capacities() const noexcept;
  // Rank 0's resolved launcher-level server arguments (Ready).
  [[nodiscard]] scheduler_ipc::RankResolvedArgs resolved_args() const;
  // Blocks until rank 0 answers (with a timeout, rank 0 first waits up to
  // timeout_s for the scheduler to idle). Thread-safe.
  [[nodiscard]] scheduler_ipc::FlushCacheReqOutput flush_cache(double timeout_s);
  [[nodiscard]] ExternalCorpusReqOutput external_corpus(ExternalCorpusReqInput);
  // Attaches, detaches or clears the HiCache storage backend; blocks until
  // rank 0 answers. Thread-safe.
  [[nodiscard]] HiCacheStorageReqOutput hicache_storage(HiCacheStorageReqInput);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Process-tree kill for the server's fatal exit (its SIGQUIT handler): kills
// every live scheduler-process group of this process and reaps its processes,
// waiting up to `wait` for them to go.
void kill_scheduler_processes(std::chrono::milliseconds wait) noexcept;

} // namespace qvac_grid
