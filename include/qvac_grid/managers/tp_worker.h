#pragma once

// The model side of one rank: the scheduler loop hands it batches and it owns
// the rank's ModelRunner (model, pools, CUDA graphs and collectives). Each
// model provides one through its rank-worker entry point.
//
// ModelRunner also keeps each request's KV placement and working recurrent
// state; the loop hands them over through the request-state calls.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/decode_cuda_graph_types.h"
#include "qvac_grid/managers/cache_controller.h"
#include "qvac_grid/mem_cache/hicache_device_pools.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/multimodal/multimodal.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/speculative/speculative_model.h"
#include "qvac_grid/mem_cache/prefix_cache_coverage.h"
#include "qvac_grid/model_executor/memory_usage.h"
#include "qvac_grid/managers/mlp_sync_batch_info.h"
#include "qvac_grid/model_executor/spec_aux_hidden_state.h"

namespace qvac_grid {
class PrefillCudaGraphRunner;
class RequestToTokenPool;
class ModelRunner;
struct CudaGraphInit;
struct SwaMappingUpdate;

// Staged startup constructs target/draft weights before the scheduler-owned
// pool/backend/graph phases. Existing callers keep eager construction until
// they adopt that flow. This is internal construction state, never a server
// option.
struct TpModelWorkerStartup {
  SpecAuxHiddenStateConfig spec_aux_config;
  bool defer_runtime_initialization = false;
};

class TpModelWorker {
public:
  // What the scheduler sizes itself by. Fixed once the worker is built.
  struct Info {
    std::optional<ModelMemoryUsage> memory_usage;
    // Captured prefill token buckets, reported by the owning ModelRunner.
    std::optional<std::vector<std::int64_t>> prefill_cuda_graph_bs;
    std::int64_t vocab_size = 0;
    // The checkpoint's EOS ids (config.json); the loop merges
    // generation_config.json's.
    std::vector<std::int64_t> eos_token_ids;
    std::int64_t kv_page_size = 0;
    std::int64_t kv_page_count = 0;
    // Recurrent-state slots (max_mamba_cache_size); 0 without recurrent
    // layers.
    std::int64_t recurrent_state_capacity = 0;
    // The recurrent kernels' chunk (mamba_cache_chunk_size); prefix
    // checkpoints fall on lcm(chunk, page).
    std::int64_t recurrent_chunk_size = 0;
    bool enable_mamba_extra_buffer = true;
    // Hybrid sliding-window models (sliding-window and full-attention layers):
    // the window (the model's sliding_window_size) and the SWA layers' KV pool
    // in pages (SWATokenToKVPoolAllocator's size_swa / page size); unset / 0
    // otherwise. The loop builds the prefix cache's components from these:
    // FULL + SWA with a window, FULL + MAMBA with recurrent slots.
    std::optional<std::int64_t> sliding_window_size;
    std::int64_t swa_kv_page_count = 0;
    // max_running_requests as the model resolved it (capped by its pools).
    std::size_t max_running_requests = 0;
    // Server arguments the worker resolves (mem_fraction_static, the attention
    // and MoE runner backends and KV dtype); /server_info reports them. Empty
    // where the flag stays unresolved.
    double mem_fraction_static = 0.;
    std::string attention_backend;
    std::string moe_runner_backend;
    std::string kv_cache_dtype;
    // forward() takes MIXED batches (a decode batch carrying a prefill
    // chunk, --enable-mixed-chunk).
    bool supports_mixed_forward = false;
    // forward() of an EXTEND batch with return_logprob returns the prompt
    // logprobs from extend_logprob_start_lens (LogitsProcessor's
    // input_token_logprobs and input_top_logprobs).
    bool supports_input_logprobs = false;
    // Engram's max_ngram_size - 1; zero for models without Engram.
    std::int64_t engram_history_width = 0;
    // A model may need wide cache sentinels intact before its own ID mapping.
    // Existing text models retain the original int32 transport contract.
    at::ScalarType engram_history_dtype = at::kInt;
    ImageSpeculativeMode image_speculative_mode = ImageSpeculativeMode::Unsupported;
    // The loaded draft model's EAGLE configuration, and whether it uses shared
    // steps or the remaining model-owned rounds.
    struct Speculative {
      enum class Kind {
        kNone,
        // launch_speculative_step / collect_speculative_step: chain or tree
        // execution with sampling, penalties, logprobs and grammars.
        kStep,
        // DSpark whole-round protocol (speculative_round).
        kDSparkRound,
      };
      Kind kind = Kind::kNone;
      std::int64_t num_steps = 0;         // --speculative-num-steps
      std::int64_t eagle_topk = 0;        // --speculative-eagle-topk
      // --speculative-num-draft-tokens: verify tokens per request, the root
      // included.
      std::int64_t num_draft_tokens = 0;
      // KV slots a request takes per verify step (get_alloc_len_per_decode).
      std::int64_t alloc_len_per_decode = 0;
      // Eagle consumes one feature per prefill token. A worker whose forward
      // already injects indexed target features only needs the full token /
      // position span and sampled tail when its session is seeded.
      enum class PrefillFeatures { FullRows, ModelInjected, None };
      PrefillFeatures prefill_features = PrefillFeatures::FullRows;
    };
    Speculative speculative;
    PrefixCacheCoverage prefix_cache_coverage;
    [[nodiscard]] bool speculative_enabled() const noexcept {
      return speculative.kind != Speculative::Kind::kNone;
    }
  };

  virtual ~TpModelWorker() = default;

  // Drive the staged startup phases on the worker-owned runner. Model workers
  // opt in by wiring their existing runner, without new owners.
  virtual void alloc_memory_pool() {
    throw std::logic_error("worker has no staged memory-pool initialization");
  }
  virtual void init_attention_backends() {
    throw std::logic_error("worker has no staged attention initialization");
  }
  virtual void init_cuda_graphs(const CudaGraphInit* = nullptr) {
    throw std::logic_error("worker has no staged graph initialization");
  }

  [[nodiscard]] virtual const Info &info() const noexcept = 0;
  // A migrated worker must support an empty local attention shard and the
  // ForwardBatch global token counts at every model layer boundary.
  virtual bool supports_dp_attention() const noexcept { return false; }
  virtual bool require_mlp_tp_gather() const noexcept { return true; }
  // Normal scheduling gathers on the parent's device group. Overlap uses the
  // scheduler-owned CPU group instead. Models only expose runner hooks.
  virtual MLPSyncBatchInfo::Exchange dp_attention_device_exchange() {
    throw std::logic_error("worker has no DP-attention device exchange");
  }
  // The TP CPU group for the worker's ModelRunner
  // (ModelRunner::set_tp_cpu_group): the scheduler's TP host exchange, used
  // on the scheduler thread while it launches a forward. Workers whose
  // backends report no late-layer rows never exchange and ignore it.
  virtual void set_dp_attention_cpu_exchange(MLPSyncBatchInfo::Exchange) {}
  // Speculation with DP attention (EAGLE on an MLP-synchronized batch). The
  // scheduler sets every shard's counts before the next launch_speculative_step
  // (request counts) or extend_speculative_batch (draft-prefill tokens and
  // requests); an empty slot or request list then runs the idle phases, so
  // every collective matches its peers'.
  [[nodiscard]] virtual bool supports_dp_speculation() const noexcept { return false; }
  virtual void set_speculative_dp_step(SpeculativeDpStep) {
    throw std::logic_error("worker has no DP-attention speculative step");
  }
  // Draft CUDA-graph compatibility vote for these rows' draft inputs.
  [[nodiscard]] virtual bool speculative_draft_cuda_graph_vote(
      std::span<const std::int64_t> /*state_slots*/) const { return true; }
  // The runner the DP prefill CUDA-graph vote reads. Null: no coordinated
  // prefill graph.
  virtual const PrefillCudaGraphRunner* prefill_cuda_graph_runner() const noexcept {
    return nullptr;
  }
  // TpModelWorker.model_runner: borrowed by draft-free speculative workers
  // and by DFLASH's staged startup.
  virtual ModelRunner& model_runner() {
    throw std::logic_error("worker has no shared ModelRunner");
  }
  // metrics_reporter installs a timer on workers' migrated model runners.
  // Workers not migrated to this instrumentation keep their existing path.
  virtual void set_device_timer(std::shared_ptr<class DeviceTimer>) {}

  // Model wiring supplies existing pools and layer routes; shared mem_cache
  // assembly owns all host sizing and transfer selection.
  virtual HiCacheDevicePools get_hicache_device_pools() const {
    throw std::logic_error("worker has no HiCache device-pool descriptors");
  }

  // The cache owns the counter, which outlives forwards. Pool bindings consume
  // its selected event on the current forward stream.
  void register_hicache_layer_transfer_counter(LayerDoneCounter* counter) {
    hicache_layer_transfer_counter_ = counter;
  }
  void set_hicache_consumer(int consumer_index) {
    if (hicache_layer_transfer_counter_)
      hicache_layer_transfer_counter_->set_consumer(consumer_index);
  }

  [[nodiscard]] virtual ModelRunnerOutput forward(ForwardBatch &batch) = 0;
  // The shared Sampler over a batch's fp32 next-token logits (modified in
  // place), enqueued without waiting; collect_sample waits for its tokens and
  // logprobs.
  [[nodiscard]] virtual std::unique_ptr<Sampler::Pending>
  launch_sample(at::Tensor &logits, const SamplingBatchInfo &info) = 0;
  [[nodiscard]] virtual std::vector<SampledToken>
  collect_sample(Sampler::Pending &pending) = 0;

  // Scheduler and attention backends share the runner's device table.
  virtual RequestToTokenPool& request_to_token_pool() {
    throw std::logic_error("worker has no shared request-to-token pool");
  }
  // Flush only the draft allocator/state; target rows belong to the scheduler.
  virtual void clear_cache_pool() {}

  // Request state. A request's sequence starts on its working recurrent
  // slot with prefix_length tokens already computed, takes its KV positions
  // through assign_kv_locations (req_to_token writes), and ends with
  // end_kv_sequence.
  virtual void begin_external_sequence(std::int64_t state_slot,
                                       std::int64_t recurrent_slot,
                                       std::int64_t prefix_length) = 0;
  virtual void assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                                   std::span<const std::int32_t> locations) = 0;
  // The req_to_token writes of one batch preparation (extend or decode), one
  // per row. A worker whose pool lives on the device can upload them together;
  // the default writes row by row.
  struct KvLocationWrite {
    std::int64_t state_slot = 0;
    std::int64_t start = 0;
    std::span<const std::int32_t> locations;
  };
  virtual void assign_kv_locations_batch(std::span<const KvLocationWrite> writes) {
    for (const KvLocationWrite &write : writes)
      assign_kv_locations(write.state_slot, write.start, write.locations);
  }
  virtual void end_kv_sequence(std::int64_t state_slot) = 0;
  [[nodiscard]] virtual std::int64_t
  kv_sequence_length(std::int64_t state_slot) const = 0;
  [[nodiscard]] virtual std::int64_t kv_page_table_entries() const = 0;
  // Copy and clear recurrent state, by recurrent slot.
  virtual void copy_recurrent_slot(std::int64_t source, std::int64_t target) = 0;
  virtual void clear_recurrent_slot(std::int64_t slot) = 0;
  // A hybrid sliding-window model's KV pool reads the SWA allocator's
  // full_to_swa_index_mapping on the device. The loop passes the reset and
  // page writes before the next forward. No-op without an SWA pool.
  virtual void sync_kv_mapping(const SwaMappingUpdate& update,
                               std::span<const std::int64_t> mapping) {
    (void)update;
    (void)mapping;
  }

  // Overlapped decode (with its FutureMap): a step whose input tokens are the
  // device state the previous step left, so it launches before that step is
  // collected. seed_tokens[row] >= 0 starts a row from a host-known token, -1
  // continues from the device. With `sampling` the step is sampled on the
  // device at once; without, sample_decode_step samples it later (delayed
  // sampling, after the previous step's result is processed). nullopt when KV
  // cannot be reserved (nothing launched).
  [[nodiscard]] virtual std::optional<DecodeStep>
  launch_decode_step(std::span<const std::int64_t> state_slots,
                     std::span<const std::int64_t> positions,
                     std::span<const std::int64_t> seed_tokens,
                     std::span<const std::int64_t> track_slots,
                     const SamplingBatchInfo *sampling) = 0;
  // Model wiring for FutureMap-resolved prefill tokens. Older adapters keep
  // their existing host-seed path until they support device decode inputs.
  virtual bool supports_device_decode_input() const noexcept { return false; }
  [[nodiscard]] virtual std::optional<DecodeStep>
  launch_decode_step_from_device(std::span<const std::int64_t>,
                                std::span<const std::int64_t>, const DecodeInput &,
                                std::span<const std::int64_t>, const SamplingBatchInfo *) {
    throw std::logic_error("worker does not support device decode inputs");
  }
  // DP attention under overlap (run after the next batch's MLP sync):
  // launch_decode_step[_from_device] whose ForwardBatch carries `mlp_sync`'s
  // global counts and votes. Committed by the sync: never nullopt. `input` is
  // null unless supports_device_decode_input().
  [[nodiscard]] virtual DecodeStep
  launch_dp_decode_step(const ScheduleBatch & /*mlp_sync*/, std::span<const std::int64_t>,
                        std::span<const std::int64_t>, std::span<const std::int64_t>,
                        std::span<const std::int64_t>, const SamplingBatchInfo *,
                        const DecodeInput * /*input*/) {
    throw std::logic_error("worker does not support DP-attention overlapped decode");
  }
  virtual void sample_decode_step(DecodeStep &step, const SamplingBatchInfo &sampling) = 0;
  // The sampled token and logprobs of every row of `step`, in row order.
  [[nodiscard]] virtual std::vector<SampledToken>
  collect_decode_step(DecodeStep &step) = 0;
  // Largest batch launch_decode_step accepts (0 without decode graphs).
  [[nodiscard]] virtual std::int64_t max_decode_step_batch() const = 0;

  // Speculative decoding with the draft model (EAGLE).
  // Host proposal algorithms consume ScheduleBatch request context. Existing
  // learned-draft workers retain their slots-only launch and its allocation
  // behavior. This is a worker capability, not a user-facing option.
  virtual bool needs_speculative_request_context() const noexcept { return false; }
  [[nodiscard]] virtual std::optional<SpeculativeStep>
  launch_speculative_batch(std::span<const SpeculativeRequestView>, std::size_t,
      std::span<const std::int64_t>, std::int64_t, const SamplingBatchInfo*,
      const std::function<void()>&) {
    throw std::logic_error("worker does not accept speculative request context");
  }
  [[nodiscard]] virtual std::optional<SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t> state_slots,
                          std::size_t num_draft_tokens,
                          std::span<const std::int64_t> track_slots,
                          std::int64_t track_interval) = 0;
  [[nodiscard]] virtual std::optional<SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t> slots, std::size_t drafts,
                          std::span<const std::int64_t> track_slots,
                          std::int64_t interval, const SamplingBatchInfo *sampling,
                          const std::function<void()> &grammar_barrier) {
    if (sampling || grammar_barrier)
      throw std::logic_error("this worker has no sampled EAGLE step");
    return launch_speculative_step(slots, drafts, track_slots, interval);
  }
  // Read accepted tokens without releasing the step or committing its host KV.
  [[nodiscard]] virtual std::vector<SpeculativeModelOutput>
  peek_speculative_step(const SpeculativeStep &,
                        std::span<const SpeculativeDecodeRequest>) {
    throw std::logic_error("this worker has no EAGLE grammar barrier");
  }
  [[nodiscard]] virtual std::vector<SpeculativeModelOutput>
  collect_speculative_step(const SpeculativeStep &step,
                           std::span<const SpeculativeDecodeRequest> requests) = 0;
  [[nodiscard]] virtual std::int64_t max_speculative_step_batch() const = 0;
  [[nodiscard]] virtual std::vector<SpeculativeModelOutput>
  speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest> requests,
      std::size_t num_draft_tokens, std::span<const std::int64_t> track_slots,
      std::int64_t track_interval) = 0;
  // The draft over a prefill chunk, ending on a device int64[1] tail_token;
  // seed starts the request's speculative session without first collecting the
  // sampled token on CPU.
  virtual void extend_speculative_sequence(std::int64_t state_slot,
                                           std::int64_t start,
                                           const at::Tensor &token_ids,
                                           const at::Tensor &positions,
                                           const at::Tensor &target_hidden_states,
                                           const at::Tensor &tail_token,
                                           bool seed) = 0;
  // Runs the draft over the whole extend batch once. Adapters without this
  // mechanism reject it rather than silently serializing.
  virtual void extend_speculative_batch(
      std::span<const SpeculativePrefillRequest>) {
    throw std::logic_error("packed speculative prefill is not implemented by this worker");
  }
  // Ends the request's speculative session; its target sequence is kept.
  virtual void end_speculative_sequence(std::int64_t state_slot) = 0;

  // DSpark rounds (Info::Speculative::Kind::kDSparkRound): one round of `rows`
  // on the shared SamplingBatchInfo, tracking recurrent state every
  // track_interval tokens (0: no tracking); the KV positions of a request's
  // rejected drafts given back; and the draft model over the last EXTEND
  // forward's tokens. A worker without rounds rejects them.
  [[nodiscard]] virtual SpeculativeRoundOutput
  speculative_round(std::span<const SpeculativeRoundRow> rows,
                    const SamplingBatchInfo &sampling, std::int64_t track_interval) {
    (void)rows;
    (void)sampling;
    (void)track_interval;
    throw std::logic_error("this model worker runs no EAGLE rounds");
  }
  virtual void truncate_kv_sequence(std::int64_t state_slot, std::int64_t length) {
    (void)state_slot;
    (void)length;
    throw std::logic_error("this model worker runs no EAGLE rounds");
  }
  virtual void draft_extend_for_prefill(std::span<const std::int64_t> input_ids) {
    (void)input_ids;
    throw std::logic_error("this model worker runs no EAGLE rounds");
  }

  // Decode CUDA graphs.
  [[nodiscard]] virtual DecodeGraphState decode_cuda_graph_state() const = 0;
  [[nodiscard]] virtual std::size_t
  decode_cuda_graph_node_count(const DecodeGraphKey &key) const = 0;
  virtual void invalidate_decode_cuda_graphs() = 0;

  // Collectives.
  [[nodiscard]] virtual bool flashinfer_allreduce_enabled() const = 0;
  [[nodiscard]] virtual std::uint64_t flashinfer_allreduce_calls() const = 0;
  virtual void shutdown_collectives() = 0;

private:
  LayerDoneCounter* hicache_layer_transfer_counter_ = nullptr;
};

} // namespace qvac_grid
