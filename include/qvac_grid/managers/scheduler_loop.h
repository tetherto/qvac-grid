#pragma once

// The scheduler of one rank: the event loop (overlap, next-batch planning,
// batch runs) and its result processing, over the shared Scheduler policy,
// prefix cache and request pool. A model only provides the TpModelWorker the
// loop drives; the scheduler processes run a SchedulerLoop on every rank.

#include <ATen/ATen.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/model_executor/decode_cuda_graph_types.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/entrypoints/arg_groups/hicache.h"
#include "qvac_grid/managers/schedule_arguments.h"
#include "qvac_grid/managers/scheduler_process.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

namespace qvac_grid {

struct DecodeGraphPlan {
  DecodeGraphExecutionKind execution_kind = DecodeGraphExecutionKind::Eager;
  DecodeGraphKey graph_key;
  std::int64_t recurrent_state_slot = -1;
  std::int64_t raw_batch_size = 0;
  std::uint64_t graph_generation = 0;
  bool graph_captured = false;
  std::vector<DecodeGraphKey> captured_graphs;

  bool operator==(const DecodeGraphPlan &) const = default;
};

// Transport-independent ownership snapshot used by the pure scheduler-to-model
// translation and digest helpers. slot is both the request-pool row and the
// ModelRunner logical state slot; row zero is never an active request.
// token_locations borrows the request's prefix-cache placement; a view is
// valid only while that placement is unchanged (within one scheduler step).
struct BatchRowView {
  std::string rid;
  std::int64_t slot = -1;
  std::span<const std::int32_t> token_locations;
  std::uint64_t sampling_seed = 0;
  bool cacheable = true;
  std::int64_t recurrent_state_slot = -1;
  bool greedy = false;
  float repetition_penalty = 1.0F;
  bool normal_target_decode = true;
  // Prompt logprobs: return_logprob, its resolved logprob_start_len (the prompt
  // length for output logprobs only) and top_logprobs_num.
  bool return_logprob = false;
  std::int64_t logprob_start_len = -1;
  std::int32_t top_logprobs_num = 0;
  // A not-yet-collected input is identified in TP consensus by its producer,
  // as FutureMap does, rather than by synchronizing its value to the host.
  std::uint64_t input_future_epoch = 0;
  std::size_t input_future_row = 0;
};

struct BatchRowResultState {
  std::string rid;
  std::int64_t kv_committed_len = 0;
};

struct EpochMetrics {
  std::uint64_t epoch = 0;
  ForwardMode mode = ForwardMode::IDLE;
  std::size_t request_count = 0;
  std::int64_t model_input_tokens = 0;
  std::uint64_t timed_decode_tokens = 0;
  std::uint64_t decode_tokens_batch_ge_2 = 0;
  std::uint64_t prefill_forward_calls = 0;
  std::uint64_t prefill_rows = 0;
  std::uint64_t prefill_input_tokens = 0;
  std::uint64_t prefill_rows_in_packed_calls = 0;
  std::uint64_t max_prefill_batch_size = 0;
  std::uint64_t mixed_epochs = 0;
  std::uint64_t mixed_prefill_rows = 0;
  std::uint64_t mixed_decode_rows = 0;
  std::uint64_t preemption_count = 0;
  std::size_t prefix_cache_hits = 0;
  std::size_t prefix_snapshots_inserted = 0;
  std::int64_t radix_cached_tokens = 0;
  std::size_t radix_snapshot_count = 0;
  std::uint64_t radix_splits = 0;
  std::uint64_t radix_evictions = 0;
  std::uint64_t radix_lock_count = 0;
  std::uint64_t request_mapping_entries = 0;
  std::uint64_t kv_page_table_entries = 0;
  std::uint64_t request_pool_capacity = 0;
  std::uint64_t request_pool_available = 0;
  std::int64_t kv_page_size = 0;
  std::int64_t kv_page_count = 0;
  std::int64_t kv_available_pages = 0;
  std::int64_t mamba_state_capacity = 0;
  std::int64_t mamba_state_available = 0;
  bool request_mapping_cleared = false;
  bool kv_page_table_cleared = false;
  bool mamba_state_cleared = false;
  bool radix_locks_cleared = false;
  std::uint64_t request_slots_high_watermark = 0;
  std::uint64_t kv_pages_high_watermark = 0;
  std::uint64_t kv_tokens_high_watermark = 0;
  std::uint64_t recurrent_slots_high_watermark = 0;
  std::uint64_t radix_locks_high_watermark = 0;
  std::uint64_t radix_snapshots_high_watermark = 0;
  bool cuda_graph_used_this_epoch = false;
  bool cuda_graph_captured_this_epoch = false;
  std::uint64_t cuda_graph_nodes = 0;
  std::uint64_t cuda_graph_capture_count = 0;
  std::uint64_t cuda_graph_replay_count = 0;
  bool concurrent_batch_cuda_graph_used = false;
  bool flashinfer_allreduce_enabled = false;
  std::uint64_t flashinfer_allreduce_calls = 0;
  double scheduling_seconds = 0.0;
  double model_seconds = 0.0;
  ResourceObservation resources_before;
  ResourceObservation resources_after;
};

struct EpochResult {
  std::uint64_t epoch = 0;
  std::string plan_digest;
  std::string result_digest;
  ForwardMode mode = ForwardMode::IDLE;
  std::optional<ScheduleBatch> model_batch;
  SchedulerOutputBatch scheduler_output;
  std::optional<scheduler_ipc::BatchTokenIDOutput> token_output;
  EpochMetrics metrics;
  bool should_exit = false;
};

using PlanReady = RankExecution::PlanReady;

// Calls plan_ready once. If it throws, cleanup is attempted and the original
// exception is rethrown even when cleanup itself fails. Transport supervisors
// must treat that exception as TP-group-fatal and terminate every rank; no
// worker output is produced for a failed consensus.
void invoke_plan_ready(const PlanReady &plan_ready,
                                  std::uint64_t epoch,
                                  std::string_view plan_digest,
                                  const std::function<void()> &cleanup);

// Convert the concrete scheduler protocol values to generation-config
// sampling values. Every wire field is intentional and therefore remains an
// explicit request override rather than being mistaken for an omitted value.
[[nodiscard]] ResolvedSamplingParameters resolve_scheduler_ipc_sampling(
    const GenerationConfig &generation_config,
    const scheduler_ipc::SamplingParameters &sampling);

// CPU-visible runtime scheduler configuration seam.
// chunked_prefill_size <= 0 disables chunked prefill.
[[nodiscard]] SchedulerConfig
make_scheduler_config(std::int64_t page_size,
                           std::int64_t max_prefill_tokens,
                           std::size_t max_running_requests,
                           std::int64_t chunked_prefill_size,
                           const ScheduleArguments &schedule,
                           std::optional<std::int64_t> sliding_window_size = std::nullopt,
                           std::int64_t swa_pool_tokens = 0);

// Pure CPU translation seam. Runtime views must contain one entry for every
// scheduler row and token_locations must already cover its target sequence.
// vocab_size clamps the prompt-logprob token ids of rows with return_logprob.
[[nodiscard]] ScheduleBatch prepare_forward_inputs(
    const ScheduleBatch &batch,
    std::span<const BatchRowView> runtime_views, std::int64_t vocab_size);

// The model forwards of one scheduler epoch: the batch itself after its
// mixed prefill/decode boundary is validated. A mixed batch runs as one forward
// (ForwardMode::MIXED).
[[nodiscard]] std::vector<ScheduleBatch>
model_execution_batches(const ScheduleBatch &batch);

// Compatibility wrapper for the batch-one bucket.
[[nodiscard]] DecodeGraphPlan single_request_decode_graph_plan(
    bool graph_enabled, std::uint64_t graph_generation, bool graph_captured,
    const ScheduleBatch &batch,
    std::span<const BatchRowView> runtime_views);

// Decode graph buckets. The smallest configured bucket at
// least as large as the live batch is selected; unused rows are mapped to the
// permanently reserved padding slot zero. A bucket is captured once and then
// replayed until its generation is invalidated.
[[nodiscard]] DecodeGraphPlan
decode_graph_plan(bool graph_enabled,
                       const DecodeGraphState &graph_state,
                       const ScheduleBatch &batch,
                       std::span<const BatchRowView> runtime_views);

// Stable logical digest; it intentionally excludes addresses, process IDs,
// timing, physical KV locations, and all other rank-local incidental state.
[[nodiscard]] std::string
batch_plan_digest(std::uint64_t epoch,
                       const std::optional<ScheduleBatch> &batch,
                       std::span<const BatchRowView> runtime_views,
                       DecodeGraphPlan graph_plan = {});

[[nodiscard]] std::string
batch_result_digest(std::uint64_t epoch,
                         const SchedulerOutputBatch &output,
                         std::span<const BatchRowResultState> result_states);

// Empty scheduler output has no wire representation. Nonempty output is
// validated against scheduler_ipc before it is returned to the transport.
[[nodiscard]] std::optional<scheduler_ipc::BatchTokenIDOutput>
make_batch_token_output(
    const SchedulerOutputBatch &output,
    std::span<const scheduler_ipc::RequestMetrics> metrics, std::uint64_t epoch,
    const std::string &plan_digest);

[[nodiscard]] std::optional<scheduler_ipc::BatchTokenIDOutput>
make_batch_token_output(
    const SchedulerOutputBatch &output,
    std::span<const scheduler_ipc::RequestMetrics> metrics,
    std::span<const std::vector<scheduler_ipc::BatchTokenIDOutput::TokenLogprob>>
        logprobs,
    std::uint64_t epoch, const std::string &plan_digest);

struct SchedulerLoopConfig {
  // The checkpoint directory: generation_config.json, the tokenizer (stop
  // strings) and the grammar compiler.
  std::filesystem::path model_directory;
  // CUDA device index; negative keeps the loop on the host (tests).
  int device = 0;
  std::int64_t max_sequence_length = 0;
  // !--disable-radix-cache: the unified radix prefix cache.
  bool enable_radix_cache = true;
  // Resolved HiCache arguments. Attachment waits for the launcher CPU
  // group, before rank readiness; default-off performs no host allocation.
  HiCacheArguments hicache;
  // HiCache storage inputs: resolved --served-model-name,
  // --file-storage-path and --enable-metrics.
  std::string served_model_name;
  std::optional<std::string> file_storage_path;
  bool enable_metrics = false;
  // --mamba-track-interval: decode checkpoints every this many tokens.
  std::int64_t mamba_track_interval = 256;
  // --hybrid-cache-checkpoints-level.
  int hybrid_cache_checkpoints_level = 2;
  // add_spec_decode_headroom_pages: the whole pages a speculative verify step
  // that allocates anyway takes beyond its page-aligned need when the pool
  // has room; resolved from the speculative algorithm (0: none).
  std::int64_t spec_decode_headroom_pages = 0;
  // --chunked-prefill-size: 0 = the GPU-memory tier default, negative disables
  // chunking.
  std::int64_t chunked_prefill_size = 0;
  // --enable-deterministic-inference: the Sampler draws with
  // multinomial_with_seed from each request's seed and position.
  bool deterministic_inference = false;
  // The speculative algorithm's name in upper case (EAGLE, DFLASH, DSPARK,
  // NGRAM), empty without speculative decoding. Requests with min_p > 0 are
  // refused under speculative decoding.
  std::string speculative_algorithm;
  std::uint64_t random_seed = 0;
  // The server's scheduling arguments.
  ScheduleArguments schedule;
  // This rank's TP rank; rank 0 logs the decode statistics.
  int tp_rank = 0;
  // Tensor-parallel world size for GPU-memory-tier defaults.
  int tp_size = 1;
};

class SchedulerLoop final : public RankExecution {
public:
  SchedulerLoop(std::unique_ptr<TpModelWorker> worker, SchedulerLoopConfig config);
  ~SchedulerLoop() override;
  [[nodiscard]] LoadSnapshot get_loads() const override;
  void start_scheduler_time_accounting() override;
  void record_scheduler_active() override;
  void record_scheduler_idle() override;
  void set_grammar_sync(std::function<void(std::vector<std::uint8_t>&)> sync) override;
  void set_custom_cpu_groups(std::shared_ptr<CustomCpuGroupFactory> groups) override;
  void set_ingress_activity(std::shared_ptr<IngressActivity> activity) override;
  void set_dp_attention(const ParallelTopology&, MLPSyncBatchInfo::Exchange) override;
  void set_cpu_group(std::shared_ptr<CpuGroup> group, std::shared_ptr<CpuGroup> world) override;

  SchedulerLoop(const SchedulerLoop &) = delete;
  SchedulerLoop &operator=(const SchedulerLoop &) = delete;

  [[nodiscard]] bool
  submit(const scheduler_ipc::TokenizedGenerateReqInput &request) override;
  [[nodiscard]] StepResult abort(const scheduler_ipc::AbortReq &request) override;
  // plan_ready runs after scheduling, before the forward. Its failure
  // releases local ownership, clears the in-flight scheduler batch, and
  // propagates out of this call; the supervisor then stops every rank.
  [[nodiscard]] StepResult execute_epoch(const scheduler_ipc::SchedulerStep &step,
                                         PlanReady plan_ready) override;
  [[nodiscard]] std::size_t active_request_count() const noexcept override;
  [[nodiscard]] bool is_fully_idle() const override;
  [[nodiscard]] std::vector<scheduler_ipc::AbortReq>
  poll_timeout_aborts() const override;
  void shutdown_collectives() override;
  [[nodiscard]] bool supports_input_logprobs() const noexcept override;
  [[nodiscard]] scheduler_ipc::PoolCapacities
  pool_capacities() const noexcept override;
  [[nodiscard]] scheduler_ipc::RankResolvedArgs resolved_args() const override;
  [[nodiscard]] bool flush_cache() override;
  [[nodiscard]] std::optional<ExternalCorpusReqOutput> handle_external_corpus(ExternalCorpusReqInput) override;
  [[nodiscard]] std::vector<ExternalCorpusReqOutput> check_pending_corpus_load() override;
  [[nodiscard]] HiCacheStorageReqOutput handle_hicache_storage(const HiCacheStorageReqInput& req) override;
  [[nodiscard]] bool has_pending_corpus_load() const noexcept override;

  [[nodiscard]] ResourceObservation observe_resources() const;
  // Explicit recapture boundary for model/topology or graph-policy changes.
  // Invalidation is rejected while requests own mutable runtime state.
  void invalidate_cuda_graphs();

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace qvac_grid
