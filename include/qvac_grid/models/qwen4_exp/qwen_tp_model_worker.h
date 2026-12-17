#pragma once

// Qwen4Exp's TpModelWorker: the ModelRunner of one rank, or of every rank on
// one device (single-GPU pseudo tensor parallelism), built from Qwen4Exp's
// kernel package. The shared SchedulerLoop drives it.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>

#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"

namespace qvac_grid {

struct FlashinferAllreduceRendezvous;

class QwenTpModelWorker final : public TpModelWorker {
public:
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  // Rejects, before any CUDA work, a topology the Qwen4Exp kernels do not
  // cover (rank-local TP2, or both TP2 ranks on one device).
  QwenTpModelWorker(const std::filesystem::path &model_directory,
                    QwenKernelArtifacts artifacts, int device,
                    std::int64_t max_sequence_length, std::int64_t layer_limit,
                    std::size_t max_running_requests,
                    std::int64_t max_total_tokens,
                    // Recurrent-state slots (max_mamba_cache_size); 0 sizes
                    // the pool from profiled free memory.
                    std::int64_t max_mamba_cache_size,
                    double mem_fraction_static,
                    double mamba_full_memory_ratio,
                    bool radix_cache,
                    std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous,
                    // > 1 runs that many ranks in this process on the one
                    // device.
                    int local_ranks,
                    // The shared Sampler's --random-seed (the same on every
                    // rank) and resolved --sampling-backend.
                    std::uint64_t random_seed, SamplingBackend sampling_backend,
                    bool enable_cuda_graph, std::int64_t prefill_capture_tokens = 0,
                    // --enable-torch-symm-mem, and --max-running-requests as
                    // given (nullopt when unset), which sizes the logits
                    // gatherer.
                    bool enable_torch_symm_mem = false,
                    std::optional<std::size_t> requested_max_running_requests = std::nullopt,
                 LinearAttnBackendOptions linear_attention = {},
                    std::int64_t chunked_prefill_size = 0,
      QwenModelRuntimeOptions runtime_options = {},
      std::uint32_t speculative_num_draft_tokens = 0,
      // DFLASH: the target's capture layers, and pools/backends/graphs left to
      // the shared worker's staged startup.
      TpModelWorkerStartup startup = {});

  std::unique_ptr<EagleDraftWorker> take_draft_worker() { return std::move(draft_worker_); }

  // The startup phases on this rank's runner (target first, then the draft).
  void alloc_memory_pool() override;
  void init_attention_backends() override;
  void init_cuda_graphs(const CudaGraphInit* init = nullptr) override;
  ModelRunner& model_runner() override { return *runner_; }

  [[nodiscard]] const Info &info() const noexcept override { return info_; }
  // One-node attention DP on the shared scheduler: the runner synchronizes MLP
  // batches; empty shards forward IDLE.
  bool supports_dp_attention() const noexcept override {
    return model_->dp_attention() != nullptr;
  }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override;
  // The device pools: KV with its QSA indexer, recurrent/PLE state and, under
  // NEXTN, the packed draft KV. Shared mem_cache owns the host stack.
  HiCacheDevicePools get_hicache_device_pools() const override;
  void set_device_timer(std::shared_ptr<DeviceTimer> timer) override {
    runner_->set_device_timer(std::move(timer));
  }

  [[nodiscard]] ModelRunnerOutput forward(ForwardBatch &batch) override {
    return runner_->forward(batch);
  }
  [[nodiscard]] std::unique_ptr<Sampler::Pending>
  launch_sample(at::Tensor &logits, const SamplingBatchInfo &info) override {
    return runner_->sampler().launch(logits, info);
  }
  [[nodiscard]] std::vector<SampledToken>
  collect_sample(Sampler::Pending &pending) override {
    return runner_->sampler().collect(pending);
  }

  void begin_external_sequence(std::int64_t state_slot,
                               std::int64_t recurrent_slot,
                               std::int64_t prefix_length) override {
    runner_->begin_external_sequence(state_slot, recurrent_slot, prefix_length);
  }
  void assign_kv_locations(std::int64_t state_slot, std::int64_t start,
                           std::span<const std::int32_t> locations) override {
    runner_->assign_kv_locations(state_slot, start, locations);
  }
  void end_kv_sequence(std::int64_t state_slot) override {
    runner_->end_kv_sequence(state_slot);
  }
  [[nodiscard]] std::int64_t
  kv_sequence_length(std::int64_t state_slot) const override {
    return runner_->kv_sequence_length(state_slot);
  }
  [[nodiscard]] std::int64_t kv_page_table_entries() const override {
    return runner_->kv_page_table_entries();
  }
  void copy_recurrent_slot(std::int64_t source, std::int64_t target) override {
    runner_->copy_recurrent_slot(source, target);
  }
  void clear_recurrent_slot(std::int64_t slot) override {
    runner_->clear_recurrent_slot(slot);
  }

  [[nodiscard]] std::optional<DecodeStep>
  launch_decode_step(std::span<const std::int64_t> state_slots,
                     std::span<const std::int64_t> positions,
                     std::span<const std::int64_t> seed_tokens,
                     std::span<const std::int64_t> track_slots,
                     const SamplingBatchInfo *sampling) override {
    return model_->launch_decode_step(state_slots, positions, seed_tokens,
                                      track_slots, sampling);
  }
  void sample_decode_step(DecodeStep &step, const SamplingBatchInfo &sampling) override {
    model_->sample_decode_step(step, sampling);
  }
  bool supports_device_decode_input() const noexcept override { return true; }
  std::optional<DecodeStep> launch_decode_step_from_device(
      std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
      const DecodeInput &input, std::span<const std::int64_t> tracks,
      const SamplingBatchInfo *sampling) override {
    return model_->launch_decode_step(slots, positions,
        std::vector<std::int64_t>(slots.size(), -1), tracks, sampling, &input);
  }
  [[nodiscard]] DecodeStep launch_dp_decode_step(
      const ScheduleBatch &mlp_sync, std::span<const std::int64_t> slots,
      std::span<const std::int64_t> positions, std::span<const std::int64_t> seeds,
      std::span<const std::int64_t> tracks, const SamplingBatchInfo *sampling,
      const DecodeInput *input) override {
    auto step = model_->launch_decode_step(
        slots, positions,
        input ? std::vector<std::int64_t>(slots.size(), -1)
              : std::vector<std::int64_t>(seeds.begin(), seeds.end()),
        tracks, sampling, input, &mlp_sync);
    if (!step) throw std::logic_error("Qwen4Exp synchronized decode step did not launch");
    return std::move(*step);
  }
  [[nodiscard]] std::vector<SampledToken>
  collect_decode_step(DecodeStep &step) override {
    return model_->collect_decode_step(step);
  }
  [[nodiscard]] std::int64_t max_decode_step_batch() const override {
    return model_->max_decode_step_batch();
  }

  [[nodiscard]] std::optional<SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t> state_slots,
                          std::size_t num_draft_tokens,
                          std::span<const std::int64_t> track_slots,
                          std::int64_t track_interval) override {
    return model_->launch_speculative_step(state_slots, num_draft_tokens,
                                           track_slots, track_interval);
  }
  [[nodiscard]] std::optional<SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t> slots, std::size_t drafts,
                          std::span<const std::int64_t> track_slots,
                          std::int64_t interval, const SamplingBatchInfo *sampling,
                          const std::function<void()> &grammar_barrier) override {
    return model_->launch_speculative_step(slots, drafts, track_slots, interval,
                                           sampling, grammar_barrier);
  }
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  peek_speculative_step(const SpeculativeStep &step,
                        std::span<const SpeculativeDecodeRequest> requests) override {
    return model_->peek_speculative_step(step, requests);
  }
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  collect_speculative_step(
      const SpeculativeStep &step,
      std::span<const SpeculativeDecodeRequest> requests) override {
    return model_->collect_speculative_step(step, requests);
  }
  [[nodiscard]] std::int64_t max_speculative_step_batch() const override {
    return model_->max_speculative_step_batch();
  }
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest> requests,
      std::size_t num_draft_tokens, std::span<const std::int64_t> track_slots,
      std::int64_t track_interval) override {
    return model_->speculative_decode_greedy_batch(requests, num_draft_tokens,
                                                   track_slots, track_interval);
  }
  void extend_speculative_sequence(std::int64_t state_slot, std::int64_t start,
                                   const at::Tensor &token_ids,
                                   const at::Tensor &positions,
                                   const at::Tensor &target_hidden_states,
                                   const at::Tensor &tail_token, bool seed) override {
    model_->extend_speculative_sequence(state_slot, start, token_ids,
                                        positions, target_hidden_states,
                                        tail_token, seed);
  }
  void extend_speculative_batch(
      std::span<const SpeculativePrefillRequest> requests) override {
    model_->extend_speculative_batch(requests);
  }
  void end_speculative_sequence(std::int64_t state_slot) override {
    model_->end_speculative_sequence(state_slot);
  }

  [[nodiscard]] DecodeGraphState decode_cuda_graph_state() const override {
    return model_->decode_cuda_graph_state();
  }
  [[nodiscard]] std::size_t
  decode_cuda_graph_node_count(const DecodeGraphKey &key) const override {
    return model_->decode_cuda_graph_node_count(key);
  }
  void invalidate_decode_cuda_graphs() override {
    model_->invalidate_decode_cuda_graphs();
  }

  [[nodiscard]] bool flashinfer_allreduce_enabled() const override {
    return runner_->flashinfer_allreduce_enabled();
  }
  [[nodiscard]] std::uint64_t flashinfer_allreduce_calls() const override {
    return runner_->flashinfer_allreduce_calls();
  }
  void shutdown_collectives() override { runner_->shutdown_collectives(); }

private:
  void refresh_worker_info();
  std::unique_ptr<ModelRunner> runner_;
  QwenExecutableModel *model_ = nullptr;  // owned by runner_
  Info info_;
  int device_ = 0;
  std::optional<std::size_t> requested_max_running_requests_;
  std::uint32_t speculative_num_draft_tokens_ = 0;
  std::int64_t prefill_capture_tokens_ = 0;
  bool enable_cuda_graph_ = false;
  std::unique_ptr<EagleDraftWorker> draft_worker_;
};

} // namespace qvac_grid
