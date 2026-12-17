#pragma once
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/model_executor/model_runner.h"

namespace qvac_grid {
// A TpModelWorker owning the draft ModelRunner.
// Drafts use typed runner forwards and the target sampler, never a scheduler.
class DraftTpModelWorker final : public TpModelWorker {
 public:
  explicit DraftTpModelWorker(std::unique_ptr<ModelRunner> runner) : runner_(std::move(runner)) {
    if (!runner_) throw std::invalid_argument("draft worker requires a ModelRunner");
  }
  ~DraftTpModelWorker() override { runner_->release_cuda_graphs(); }
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  void clear_cache_pool() override { runner_->reset_state(); }
  const Info& info() const noexcept override { return info_; }
  ModelRunner& runner() const noexcept { return *runner_; }
  void set_memory_usage(ModelMemoryUsage usage) { runner_->memory_usage = usage; info_.memory_usage = std::move(usage); }
  void set_device_timer(std::shared_ptr<DeviceTimer> t) override { runner_->set_device_timer(std::move(t)); }
  ModelRunnerOutput forward(ForwardBatch& b) override { return runner_->forward(b); }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& l,const SamplingBatchInfo& s) override { return runner_->sampler().launch(l,s); }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override { return runner_->sampler().collect(p); }
  void begin_external_sequence(std::int64_t slot,std::int64_t recurrent,std::int64_t prefix) override { runner_->begin_external_sequence(slot,recurrent,prefix); }
  void assign_kv_locations(std::int64_t slot,std::int64_t start,std::span<const std::int32_t> locations) override { runner_->assign_kv_locations(slot,start,locations); }
  void end_kv_sequence(std::int64_t slot) override { runner_->end_kv_sequence(slot); }
  std::int64_t kv_sequence_length(std::int64_t s) const override { return runner_->draft_sequence_length(s); }
  std::int64_t kv_page_table_entries() const override { return runner_->kv_page_table_entries(); }
  void copy_recurrent_slot(std::int64_t a,std::int64_t b) override { runner_->copy_recurrent_slot(a,b); }
  void clear_recurrent_slot(std::int64_t s) override { runner_->clear_recurrent_slot(s); }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int64_t>,const SamplingBatchInfo*) override { throw std::logic_error("draft worker uses typed draft forward"); }
  void sample_decode_step(DecodeStep&,const SamplingBatchInfo&) override { throw std::logic_error("draft sampling belongs to EAGLE worker"); }
  std::vector<SampledToken> collect_decode_step(DecodeStep&) override { throw std::logic_error("draft worker has no decode step"); }
  std::int64_t max_decode_step_batch() const override { return 0; }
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
  DecodeGraphState decode_cuda_graph_state() const override { return {}; }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&) const override { return 0; }
  void invalidate_decode_cuda_graphs() override { runner_->release_cuda_graphs(); }
  bool flashinfer_allreduce_enabled() const override { return runner_->flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return runner_->flashinfer_allreduce_calls(); }
  void shutdown_collectives() override { runner_->release_cuda_graphs(); }
 private:
  std::unique_ptr<ModelRunner> runner_;
  Info info_;
};
} // namespace qvac_grid
