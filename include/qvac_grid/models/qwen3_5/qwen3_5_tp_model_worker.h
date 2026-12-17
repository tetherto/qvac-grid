#pragma once

// Qwen3.5's target TpModelWorker and ModelRunner. Startup initializes the
// draft alongside memory profiling, then transfers it to the shared EAGLE
// wrapper before the scheduler starts.

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/models/qwen3_5/hybrid_runtime_options.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_executable_model.h"

namespace qvac_grid {
class EagleDraftWorker;
class Qwen3_5EagleDraftWorker;

class Qwen3_5TpModelWorker final : public TpModelWorker {
public:
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  // Loads the model, sizes its pools from the memory left and captures its
  // CUDA graphs on the calling thread. `options` holds the server flags;
  // options() returns them with the sizes resolved. The Sampler runs from
  // options.random_seed (drawn here at random when unset).
  // A context with one local device and a TP size above one is a
  // process-rank worker: one rank of a TP group spanning processes, whose
  // FlashInfer all-reduce workspace is exchanged through `rendezvous`.
  Qwen3_5TpModelWorker(const ModelRuntimeContext &context,
                       std::shared_ptr<AotKernelPackage> package,
                       HybridRuntimeOptions options,
                       std::shared_ptr<FlashinferAllreduceRendezvous> rendezvous = nullptr,
                       TpModelWorkerStartup startup = {});
  ~Qwen3_5TpModelWorker() override;

  ModelRunner& model_runner() override { return *runner_; }
  void alloc_memory_pool() override;
  void init_attention_backends() override;
  void init_cuda_graphs(const CudaGraphInit* = nullptr) override;

  [[nodiscard]] const Info &info() const noexcept override { return info_; }
  HiCacheDevicePools get_hicache_device_pools() const override;
  void set_device_timer(std::shared_ptr<DeviceTimer> timer) override {
    runner_->set_device_timer(std::move(timer));
  }
  [[nodiscard]] const HybridRuntimeOptions &options() const noexcept {
    return model_->options();
  }
  [[nodiscard]] Qwen3_5ExecutableModel &model() noexcept { return *model_; }
  [[nodiscard]] const AotKernelPackage &package() const noexcept { return *package_; }
  [[nodiscard]] const PackageKernels &kernels() const noexcept { return *kernels_; }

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
  // Drops the rejected draft positions' KV locations after a verify.
  void truncate_kv_sequence(std::int64_t state_slot, std::int64_t length) override {
    runner_->truncate_kv_sequence(state_slot, length);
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

  // Overlapped decode steps. track_slots, when given, holds each row's
  // track slot or -1: the step copies a tracked row's working recurrent
  // state there after its forward.
  [[nodiscard]] std::optional<DecodeStep>
  launch_decode_step(std::span<const std::int64_t> state_slots,
                     std::span<const std::int64_t> positions,
                     std::span<const std::int64_t> seed_tokens,
                     std::span<const std::int64_t> track_slots,
                     const SamplingBatchInfo *sampling) override;
  bool supports_device_decode_input() const noexcept override { return true; }
  std::optional<DecodeStep> launch_decode_step_from_device(
      std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
      const DecodeInput &input, std::span<const std::int64_t> tracks,
      const SamplingBatchInfo *sampling) override;
  void sample_decode_step(DecodeStep &step, const SamplingBatchInfo &sampling) override {
    model_->sample_decode_step(step, sampling);
  }
  [[nodiscard]] std::vector<SampledToken>
  collect_decode_step(DecodeStep &step) override {
    return model_->collect_decode_step(step);
  }
  [[nodiscard]] std::int64_t max_decode_step_batch() const override {
    return model_->max_decode_step_batch();
  }

  // Transfer ownership to the shared speculative wrapper after startup.
  [[nodiscard]] std::unique_ptr<EagleDraftWorker> take_draft_worker();

  // Qwen3.5 uses whole rounds through its EAGLE wrapper, never step calls.
  [[nodiscard]] std::optional<SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t>, std::size_t,
                          std::span<const std::int64_t>, std::int64_t) override;
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  collect_speculative_step(const SpeculativeStep &,
                           std::span<const SpeculativeDecodeRequest>) override;
  [[nodiscard]] std::int64_t max_speculative_step_batch() const override { return 0; }
  [[nodiscard]] std::vector<SpeculativeModelOutput>
  speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>, std::size_t,
                                  std::span<const std::int64_t>, std::int64_t) override;
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor &,
                                   const at::Tensor &, const at::Tensor &, const at::Tensor &,
                                   bool) override;
  void end_speculative_sequence(std::int64_t) override;

  [[nodiscard]] DecodeGraphState decode_cuda_graph_state() const override;
  [[nodiscard]] std::size_t
  decode_cuda_graph_node_count(const DecodeGraphKey &key) const override;
  void invalidate_decode_cuda_graphs() override;

  [[nodiscard]] bool flashinfer_allreduce_enabled() const override {
    return runner_->flashinfer_allreduce_enabled();
  }
  [[nodiscard]] std::uint64_t flashinfer_allreduce_calls() const override {
    return runner_->flashinfer_allreduce_calls();
  }
  void shutdown_collectives() override { runner_->shutdown_collectives(); }

private:
  void refresh_worker_info();
  std::optional<DecodeStep> launch_decode_step_impl(
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      const SamplingBatchInfo *, const DecodeInput *);
  std::shared_ptr<AotKernelPackage> package_;
  std::shared_ptr<PackageKernels> kernels_;
  std::unique_ptr<AutotuneTable> tuning_;
  std::unique_ptr<ModelRunner> runner_;
  Qwen3_5ExecutableModel *model_ = nullptr;  // owned by runner_
  Info info_;
  std::unique_ptr<Qwen3_5EagleDraftWorker> draft_worker_;
};

} // namespace qvac_grid
