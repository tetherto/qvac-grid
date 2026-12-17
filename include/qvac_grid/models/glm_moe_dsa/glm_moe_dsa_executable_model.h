#pragma once

#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_model.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {

class AotKernelPackage;
class DSATokenToKVPool;
struct FlashinferAllreduceRendezvous;
struct ModelRuntimeContext;
struct SchedulerProcessArguments;

// The runner-owned request rows and the DSA latent/index pool.
struct GlmMoeDsaPools {
  std::shared_ptr<RequestToTokenPool> requests;
  std::shared_ptr<DSATokenToKVPool> dsa;
};

// ModelRunner's model for GlmMoeDsaForCausalLM. Weights load in
// load_weights (ModelRunner.initialize); the modules are built right after,
// over the loaded parameters. Pools are profiled and bound afterwards.
class GlmMoeDsaExecutableModel final : public ExecutableModel {
 public:
  using Build = std::function<std::unique_ptr<GlmMoeDsaModel>()>;
  GlmMoeDsaExecutableModel(GlmMoeDsaConfig, Build build, RotaryCacheReservation);
  std::string_view architecture() const noexcept override { return "GlmMoeDsaForCausalLM"; }
  std::int64_t vocab_size() const noexcept override { return vocab_size_; }
  void load_weights() override;
  RotaryCacheReservation rotary_cache_reservation() const override;
  void bind_pools(GlmMoeDsaPools);
  void alloc_memory_pool() override;
  ModelRunnerOutput forward(ForwardBatch&, std::int64_t split_forward_count = 1) override;
  void begin_external_sequence(std::int64_t, std::int64_t) override;
  void end_sequence(std::int64_t) override;
  void reset_state() override;
  [[nodiscard]] CudaGraphInit::Decode decode_graph_init(ModelRunner&, const std::vector<std::int64_t>&);
  [[nodiscard]] at::Tensor forward_decode_graph(ForwardBatch&);
  // Eager TARGET_VERIFY (EAGLE): every row's logits and, with FULL capture,
  // the model.norm hidden rows that seed the NEXTN draft extend.
  [[nodiscard]] LogitsProcessorOutput forward_target_verify(ForwardBatch&);
  // The same forward under a verify CUDA graph: the graph input plans the
  // attention metadata.
  [[nodiscard]] LogitsProcessorOutput forward_target_verify_graph(ForwardBatch&);
  [[nodiscard]] GlmMoeDsaModel& model() const;
  [[nodiscard]] const GlmMoeDsaPools& pools() const noexcept { return pools_; }
  [[nodiscard]] const GlmMoeDsaConfig& config() const noexcept { return config_; }
 private:
  GlmMoeDsaConfig config_;
  std::int64_t vocab_size_;
  Build build_;
  RotaryCacheReservation rope_reservation_;
  std::unique_ptr<GlmMoeDsaModel> model_;
  GlmMoeDsaPools pools_;
  std::vector<bool> active_;
};

class GlmMoeDsaTpModelWorker final : public TpModelWorker {
 public:
  GlmMoeDsaTpModelWorker(std::unique_ptr<ModelRunner>, Info);
  ~GlmMoeDsaTpModelWorker() override;
  const Info& info() const noexcept override { return info_; }
  // Attention DP (--attn-dp-size > 1): MLP-synchronized batches, idle shards.
  bool supports_dp_attention() const noexcept override { return runner_->dp_attention_enabled(); }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override;
  DecodeStep launch_dp_decode_step(const ScheduleBatch&, std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, const SamplingBatchInfo*, const DecodeInput*) override;
  ModelRunner& runner() noexcept { return *runner_; }
  RequestToTokenPool& request_to_token_pool() override { return *runner_->request_pool(); }
  void update_runtime_info();
  void set_mem_fraction_static(double fraction) { info_.mem_fraction_static = fraction; }
  void set_device_timer(std::shared_ptr<DeviceTimer> t) override { runner_->set_device_timer(std::move(t)); }
  ModelRunnerOutput forward(ForwardBatch& b) override { return runner_->forward(b); }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& l, const SamplingBatchInfo& s) override {
    return runner_->sampler().launch(l, s);
  }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override { return runner_->sampler().collect(p); }
  void begin_external_sequence(std::int64_t, std::int64_t, std::int64_t) override;
  void assign_kv_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override;
  void end_kv_sequence(std::int64_t) override;
  void truncate_kv_sequence(std::int64_t s, std::int64_t l) override { runner_->truncate_kv_sequence(s, l); }
  std::int64_t kv_sequence_length(std::int64_t s) const override { return runner_->kv_sequence_length(s); }
  std::int64_t kv_page_table_entries() const override { return runner_->kv_page_table_entries(); }
  void copy_recurrent_slot(std::int64_t, std::int64_t) override {
    throw std::logic_error("GlmMoeDsaForCausalLM has no recurrent state");
  }
  void clear_recurrent_slot(std::int64_t) override {
    throw std::logic_error("GlmMoeDsaForCausalLM has no recurrent state");
  }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>, const SamplingBatchInfo*) override;
  void sample_decode_step(DecodeStep&, const SamplingBatchInfo&) override;
  std::vector<SampledToken> collect_decode_step(DecodeStep&) override;
  std::int64_t max_decode_step_batch() const override;
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>, std::size_t,
      std::span<const std::int64_t>, std::int64_t) override {
    throw std::logic_error("GlmMoeDsa target worker requires the shared EAGLE wrapper");
  }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override {
    throw std::logic_error("GlmMoeDsa target worker has no EAGLE session");
  }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>,
      std::int64_t) override {
    throw std::logic_error("GlmMoeDsa target worker requires the shared EAGLE wrapper");
  }
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, bool) override {
    throw std::logic_error("GlmMoeDsa target worker has no draft");
  }
  void end_speculative_sequence(std::int64_t) override {
    throw std::logic_error("GlmMoeDsa target worker has no draft");
  }
  DecodeGraphState decode_cuda_graph_state() const override;
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&) const override;
  void invalidate_decode_cuda_graphs() override;
  bool flashinfer_allreduce_enabled() const override { return runner_->flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return runner_->flashinfer_allreduce_calls(); }
  void shutdown_collectives() override { runner_->shutdown_collectives(); }
 private:
  std::unique_ptr<ModelRunner> runner_;
  Info info_;
};

// NEXTN target-verify CUDA graphs on the target runner's shared speculative
// graph runner (one per bucket), and their replay (nullopt: no captured
// bucket covers the batch, verify eagerly).
void capture_glm_moe_dsa_verify(ModelRunner&, const std::vector<std::int64_t>& buckets,
                                std::int64_t width, std::int64_t requests);
std::optional<LogitsProcessorOutput> replay_glm_moe_dsa_verify(ModelRunner&, ForwardBatch&);

// Load the checkpoint, profile memory across TP ranks, allocate the DSA
// pools and build the worker (ModelAdapter::rank_worker_factory).
std::unique_ptr<TpModelWorker> make_glm_moe_dsa_rank_worker(
    const SchedulerProcessArguments&, std::shared_ptr<FlashinferAllreduceRendezvous>);

}  // namespace qvac_grid
