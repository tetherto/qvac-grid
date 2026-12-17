#pragma once
#include "qvac_grid/managers/tp_worker.h"
#include <functional>
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/models/glm5_next/glm5_next_runtime_config.h"

namespace qvac_grid {
class AutotuneTable;
// The scheduler sees only TpModelWorker. Ordinary forwards and sampling
// dispatch through ModelRunner, which also handles request placement and
// recurrent copy/clear on the shared pools.
class Glm5NextTpModelWorker final : public TpModelWorker {
 public:
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  Glm5NextTpModelWorker(std::unique_ptr<ModelRunner>, Info,
                       std::shared_ptr<const PackageKernels> = {});
  // TpModelWorker phases deferred for an external DFLASH draft: the shared
  // create_worker runs each on this loaded target, then on the draft.
  struct StagedStartup {
    std::function<Info()> alloc_memory_pool;
    std::function<void()> init_attention_backends;
    std::function<void(const CudaGraphInit*)> init_cuda_graphs;
  };
  Glm5NextTpModelWorker(std::unique_ptr<ModelRunner>, std::shared_ptr<const PackageKernels>,
                       StagedStartup);
  void alloc_memory_pool() override;
  void init_attention_backends() override;
  void init_cuda_graphs(const CudaGraphInit* = nullptr) override;
  ModelRunner& model_runner() override { return *runner_; }
  ~Glm5NextTpModelWorker() override;
  const Info& info() const noexcept override { return info_; }
  bool supports_dp_attention() const noexcept override { return runner_->dp_attention_enabled(); }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override;
  const PrefillCudaGraphRunner* prefill_cuda_graph_runner() const noexcept override {
    return runner_->prefill_graph_runner();
  }
  HiCacheDevicePools get_hicache_device_pools() const override;
  ModelRunner& runner() noexcept { return *runner_; }
  void update_runtime_info() {
    info_.memory_usage = runner_->memory_usage;
    info_.prefill_cuda_graph_bs = runner_->captured_prefill_buckets();
  }
  void retain_tuning(std::shared_ptr<AutotuneTable> tuning) { tuning_ = std::move(tuning); }
  // The resolved --mem-fraction-static the profiled pools were sized with.
  void set_mem_fraction_static(double fraction) { info_.mem_fraction_static = fraction; }
  void set_device_timer(std::shared_ptr<DeviceTimer> t) override { runner_->set_device_timer(std::move(t)); }
  ModelRunnerOutput forward(ForwardBatch& b) override { return runner_->forward(b); }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& l,const SamplingBatchInfo& s) override { return runner_->sampler().launch(l,s); }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override { return runner_->sampler().collect(p); }
  void begin_external_sequence(std::int64_t,std::int64_t,std::int64_t) override;
  void assign_kv_locations(std::int64_t,std::int64_t,std::span<const std::int32_t>) override;
  void end_kv_sequence(std::int64_t) override;
  std::int64_t kv_sequence_length(std::int64_t s) const override { return runner_->kv_sequence_length(s); }
  std::int64_t kv_page_table_entries() const override { return runner_->kv_page_table_entries(); }
  void copy_recurrent_slot(std::int64_t a,std::int64_t b) override { runner_->copy_recurrent_slot(a,b); }
  void clear_recurrent_slot(std::int64_t s) override { runner_->clear_recurrent_slot(s); }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,const SamplingBatchInfo*) override;
  bool supports_device_decode_input() const noexcept override { return true; }
  std::optional<DecodeStep> launch_decode_step_from_device(
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      const DecodeInput&, std::span<const std::int64_t>, const SamplingBatchInfo*) override;
  DecodeStep launch_dp_decode_step(const ScheduleBatch&, std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, const SamplingBatchInfo*, const DecodeInput*) override;
  void sample_decode_step(DecodeStep&,const SamplingBatchInfo&) override;
  std::vector<SampledToken> collect_decode_step(DecodeStep&) override;
  std::int64_t max_decode_step_batch() const override;
  // Target-only worker: speculative entry points belong to the wrapping EagleWorker.
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>,std::size_t,
      std::span<const std::int64_t>,std::int64_t) override { throw std::logic_error("target worker requires shared EAGLE wrapper"); }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override { throw std::logic_error("target worker has no EAGLE session"); }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>,
      std::size_t,std::span<const std::int64_t>,std::int64_t) override { throw std::logic_error("target worker requires shared EAGLE wrapper"); }
  void extend_speculative_sequence(std::int64_t,std::int64_t,const at::Tensor&,const at::Tensor&,
      const at::Tensor&,const at::Tensor&,bool) override { throw std::logic_error("target worker has no draft"); }
  void end_speculative_sequence(std::int64_t) override { throw std::logic_error("target worker has no draft"); }
  DecodeGraphState decode_cuda_graph_state() const override;
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&) const override;
  void invalidate_decode_cuda_graphs() override;
  bool flashinfer_allreduce_enabled() const override { return runner_->flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return runner_->flashinfer_allreduce_calls(); }
  void shutdown_collectives() override;
 private:
  void validate_info() const;
  StagedStartup staged_;
  // The hybrid backend borrows this table; destroy the runner first.
  std::shared_ptr<AutotuneTable> tuning_;
  std::shared_ptr<const PackageKernels> kernels_;
  std::unique_ptr<ModelRunner> runner_;
  Info info_;
};
}  // namespace qvac_grid
