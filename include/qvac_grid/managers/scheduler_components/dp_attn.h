#pragma once

#include "qvac_grid/managers/mlp_sync_batch_info.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

#include <chrono>
#include <functional>
#include <memory>

namespace qvac_grid {
class NcclGroup;

// Exchanges MLP-sync rows over host sockets. Called on the scheduler thread,
// before forward, never inside a CUDA graph. All TP ranks participate; this is
// not the attention-TP group. Host sockets are borrowed from the owning process
// group and must outlive the exchange. They must not be used concurrently or by
// the background rank-consensus checker.
// Root: gather=PULL, replies=one PUSH per follower in rank order.
// Follower: gather=PUSH, replies=one PULL from root.
[[nodiscard]] MLPSyncBatchInfo::Exchange make_mlp_sync_cpu_exchange(
    int rank, int world_size, scheduler_ipc::Socket* gather,
    std::vector<scheduler_ipc::Socket*> replies,
    std::chrono::milliseconds timeout);

// Device path retains the existing parent TP group; it does not initialize
// or shut down another communicator. Whole-tensor D2H once per exchange.
[[nodiscard]] MLPSyncBatchInfo::Exchange make_mlp_sync_device_exchange(
    std::shared_ptr<NcclGroup> tp_group);

// Inputs to local_prefill_cuda_graph_vote, resolved once by the scheduler from
// its worker. `can_replay_locally` borrows the worker's PrefillCudaGraphRunner
// (empty: no coordinated prefill graph). FULL prefill backends, MoE A2A,
// HiSparse, TBO, CP and beam groups are rejected before startup, so their
// vetoes are constant here.
struct PrefillCudaGraphVote {
  std::function<bool(const PrefillReplayQuery&)> can_replay_locally;
  bool breakable = false;
  bool speculative = false;     // spec_algorithm is not NONE
  bool uses_ssm_state = false;  // uses_ssm_state(model_config)
};
// MIN-reduced across DP ranks. Idle shards vote permissively; an eligible
// decode votes as its one-token-extend view so the vote and the post-sync
// decode-to-extend conversion agree. num_tokens is this rank's gathered rows.
[[nodiscard]] bool local_prefill_cuda_graph_vote(
    const ScheduleBatch* batch, std::int64_t num_tokens, const PrefillCudaGraphVote& vote);

// The scheduler owns this object; the worker supplies the exchange over its
// parent TP group.
// Inputs are prepared ScheduleBatch metadata, before ForwardBatch upload.
// Ordinary eager/graph batches, including MIXED and idle shards.
// Speculative/overlap integration precedes public activation.
class SchedulerDPAttnAdapter {
public:
  SchedulerDPAttnAdapter(ParallelTopology topology, MLPSyncBatchInfo::Exchange exchange,
                        bool require_mlp_tp_gather = true, bool disable_cuda_graph = true,
                        PrefillCudaGraphVote prefill_vote = {});
  [[nodiscard]] MLPSyncBatchInfo prepare_mlp_sync_batch(
      std::optional<ScheduleBatch>& batch, bool shutting_down = false);
  // prepare_mlp_sync_batch in two halves, the batch unmodified (for the prefill
  // candidate under speculation, and for the speculative decode step): this
  // shard's row, then the exchange.
  // `can_run_draft_cuda_graph` is the draft-graph vote; idle shards vote
  // permissively.
  [[nodiscard]] MLPSyncBatchRow row(const ScheduleBatch* batch, bool shutting_down = false,
                                    bool can_run_draft_cuda_graph = true) const;
  [[nodiscard]] MLPSyncBatchInfo synchronize(const MLPSyncBatchRow& local);
  // Applies a synchronize result for the shard whose gathered row is `local`:
  // an empty shard gets an idle batch when a peer has tokens. No-op after a
  // peer shutdown vote.
  void apply(const MLPSyncBatchInfo&, const MLPSyncBatchRow& local,
             std::optional<ScheduleBatch>& batch) const;
  [[nodiscard]] static MLPSyncBatchRow local_row(
      const ScheduleBatch* batch, bool shutting_down = false, bool disable_cuda_graph = true,
      const PrefillCudaGraphVote& prefill_vote = {});
  [[nodiscard]] const PrefillCudaGraphVote& prefill_vote() const noexcept { return prefill_vote_; }
  [[nodiscard]] bool disable_cuda_graph() const noexcept { return disable_cuda_graph_; }
  static void maybe_convert_decode_to_extend(std::optional<ScheduleBatch>& batch,
                                             bool spec_prefill_coordination = false);
private:
  ParallelTopology topology_;
  MLPSyncBatchInfo::Exchange exchange_;
  bool require_mlp_tp_gather_;
  bool disable_cuda_graph_;
  PrefillCudaGraphVote prefill_vote_;
};
}  // namespace qvac_grid
