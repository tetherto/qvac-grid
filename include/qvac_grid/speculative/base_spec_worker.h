#pragma once

#include "qvac_grid/managers/tp_worker.h"

namespace qvac_grid {
// The speculative worker owns its target, while target execution, pools and
// collectives retain one owner. The remaining abstract methods belong to each
// algorithm's forward lifecycle.
class BaseSpecWorker : public TpModelWorker {
 public:
  const Info& info() const noexcept override { return target_->info(); }
  ModelRunner& model_runner() override { return target_->model_runner(); }
  RequestToTokenPool& request_to_token_pool() override { return target_->request_to_token_pool(); }
  void set_device_timer(std::shared_ptr<DeviceTimer> timer) override { target_->set_device_timer(std::move(timer)); }
  ModelRunnerOutput forward(ForwardBatch& batch) override { return target_->forward(batch); }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& logits, const SamplingBatchInfo& sampling) override {
    return target_->launch_sample(logits, sampling);
  }
  std::vector<SampledToken> collect_sample(Sampler::Pending& pending) override { return target_->collect_sample(pending); }
  void begin_external_sequence(std::int64_t s, std::int64_t r, std::int64_t p) override { target_->begin_external_sequence(s, r, p); }
  void assign_kv_locations(std::int64_t s, std::int64_t p, std::span<const std::int32_t> l) override { target_->assign_kv_locations(s, p, l); }
  void assign_kv_locations_batch(std::span<const KvLocationWrite> writes) override { target_->assign_kv_locations_batch(writes); }
  void end_kv_sequence(std::int64_t s) override { end_speculative_sequence(s); target_->end_kv_sequence(s); }
  std::int64_t kv_sequence_length(std::int64_t s) const override { return target_->kv_sequence_length(s); }
  std::int64_t kv_page_table_entries() const override { return target_->kv_page_table_entries(); }
  void truncate_kv_sequence(std::int64_t s, std::int64_t l) override { target_->truncate_kv_sequence(s, l); }
  void copy_recurrent_slot(std::int64_t s, std::int64_t t) override { target_->copy_recurrent_slot(s, t); }
  void clear_recurrent_slot(std::int64_t s) override { target_->clear_recurrent_slot(s); }
  void sync_kv_mapping(const SwaMappingUpdate& update, std::span<const std::int64_t> mapping) override {
    target_->sync_kv_mapping(update, mapping);
  }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t> s, std::span<const std::int64_t> p,
      std::span<const std::int64_t> t, std::span<const std::int64_t> k, const SamplingBatchInfo* a) override {
    return target_->launch_decode_step(s, p, t, k, a);
  }
  bool supports_device_decode_input() const noexcept override { return target_->supports_device_decode_input(); }
  std::optional<DecodeStep> launch_decode_step_from_device(std::span<const std::int64_t> s,
      std::span<const std::int64_t> p, const DecodeInput& i, std::span<const std::int64_t> k,
      const SamplingBatchInfo* a) override { return target_->launch_decode_step_from_device(s, p, i, k, a); }
  void sample_decode_step(DecodeStep& s, const SamplingBatchInfo& a) override { target_->sample_decode_step(s, a); }
  std::vector<SampledToken> collect_decode_step(DecodeStep& s) override { return target_->collect_decode_step(s); }
  std::int64_t max_decode_step_batch() const override { return target_->max_decode_step_batch(); }
  DecodeGraphState decode_cuda_graph_state() const override { return target_->decode_cuda_graph_state(); }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey& k) const override { return target_->decode_cuda_graph_node_count(k); }
  void invalidate_decode_cuda_graphs() override { target_->invalidate_decode_cuda_graphs(); }
  bool flashinfer_allreduce_enabled() const override { return target_->flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return target_->flashinfer_allreduce_calls(); }
  void shutdown_collectives() override { target_->shutdown_collectives(); }

 protected:
  BaseSpecWorker() = default;  // Algorithm-only differential fixtures.
  std::unique_ptr<TpModelWorker> target_;
};
}  // namespace qvac_grid
