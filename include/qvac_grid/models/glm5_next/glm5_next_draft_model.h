#pragma once

#include "qvac_grid/speculative/speculative_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"

namespace qvac_grid {
// Process-rank NEXTN adapter. The scheduler owns request/token placement;
// the target owns embeddings/head. Draft KV has the target's physical slots.
// Graph capture and acceptance remain outside this model boundary.
class Glm5NextDraftModel final : public SpeculativeDraftModel {
 public:
  using Operation = std::function<at::Tensor(const at::Tensor&)>;
  Glm5NextDraftModel(const std::filesystem::path&, const Glm5NextConfig&,
      std::shared_ptr<PackageKernels>, const at::Device&, LinearParallelGroup,
      std::shared_ptr<RequestToTokenPool>, std::shared_ptr<DSATokenToKVPool>,
      std::shared_ptr<FlashAttentionOps>, std::shared_ptr<TopkV2Ops>,
      Operation embed, Operation head, Operation reduce,
      Glm5NextNextNMoeBackends moe_backends = {},
      const std::optional<DpAttentionLogitsContext>& dp = {}, bool dp_lm_head = false,
      std::function<at::Tensor(const at::Tensor&, const ForwardBatch&)> dp_head = {});
  ~Glm5NextDraftModel() override;
  SpeculativeAlgorithm algorithm() const noexcept override { return SpeculativeAlgorithm::EAGLE; }
  std::string_view architecture() const noexcept override { return "Glm5NextForConditionalGenerationNextN"; }
  SpeculativeDraftCapabilities capabilities() const noexcept override { return {true,true,true,true}; }
  void load_weights() override;
  // Compiles the draft experts' token-count kernel specializations for
  // forwards of up to max_tokens tokens, before serving.
  void prepare_kernels(std::int64_t max_tokens) { model_->prepare_kernels(max_tokens); }
  std::int64_t hidden_size() const { return config_.integer("hidden_size"); }
  std::int64_t index_topk_width() const { return config_.integer("index_topk") + index_kpool() - 1; }
  std::int64_t index_kpool() const { return pool_->descriptor().index_kpool; }
  // The draft runner builds its DSA backends from the same resolved server
  // arguments as the target (sparse/dense implementation, PDL, query
  // capacity, shared TRT-LLM workspace). Set before pool binding; FA3
  // operations are required only by an FA3 backend.
  void set_dp_step(const SpeculativeDpStep* step) override { dp_step_ = step; }
  void forward_idle(ForwardMode phase, std::int64_t width, AttentionBackend&) override;
  void set_attention_options(DsaAttentionOptions options);
  // Allocate KV only after target+draft weight profiling, as ModelRunner does.
  void bind_pools(std::shared_ptr<RequestToTokenPool>,std::shared_ptr<DSATokenToKVPool>);
  void bind_memory_pool(std::shared_ptr<RequestToTokenPool> requests,
                        std::shared_ptr<DSATokenToKVPool> pool) override {
    bind_pools(std::move(requests), std::move(pool));
  }
  bool begin_sequence(std::int64_t) override;
  bool reserve_sequence(std::int64_t,std::int64_t) override;
  void truncate_sequence(std::int64_t,std::int64_t) override;
  void end_sequence(std::int64_t) override;
  std::int64_t sequence_length(std::int64_t) const override;
  void begin_external_sequence(std::int64_t,std::int64_t) override;
  void assign_locations(std::int64_t,std::int64_t,std::span<const std::int32_t>) override;
  SpeculativeDraftOutput prefill(const at::Tensor&,const at::Tensor&,const at::Tensor&,std::int64_t) override;
  SpeculativeDraftOutput prefill_batch(const at::Tensor&,const at::Tensor&,const at::Tensor&,
      std::span<const std::int64_t>,std::span<const std::int64_t>,std::span<const std::int32_t>,
      const at::Tensor& input_embeds = {}) override;
  SpeculativeDraftOutput decode(const at::Tensor&,const at::Tensor&,const at::Tensor&,std::int64_t,bool = false) override;
  SpeculativeDraftOutput decode_batch(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&) override;
  SpeculativeDraftOutput decode_graph(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,
      const SpeculativeStepState* = nullptr) override;
  at::Tensor draft_graph(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,
      const SpeculativeStepState&,std::size_t,std::span<ForwardBatch>) override;
  AttentionBackend& draft_attention_backend(std::size_t,std::size_t) override;
  AttentionBackend& draft_extend_attention_backend() override;
  SpeculativeStepState step_state() const override;
  SpeculativeStepState step_state_rows() const override;
  SpeculativeDraftOutput extend_graph(const at::Tensor&,const at::Tensor&,const at::Tensor&,
      const at::Tensor&,const at::Tensor&,ForwardBatch&) override;
  // Device-only inputs for the shared graph owner. CPU vectors are capture
  // fill values; all live lengths, request rows and cache locations stay on GPU.
  ForwardBatch graph_batch(ForwardMode,const at::Tensor& positions,const at::Tensor& slots,
      const at::Tensor& select_index = {}) const override;
 private:
  SpeculativeDraftOutput forward(ForwardBatch&,const at::Tensor&,const at::Tensor&,
      AttentionBackend&,const at::Tensor& carry = {},const at::Tensor& select = {});
  std::unique_ptr<AttentionBackend> make_backend();
  std::size_t slot_index(std::int64_t) const;
  std::filesystem::path directory_;
  Glm5NextConfig config_;
  std::shared_ptr<PackageKernels> kernels_;
  at::Device device_;
  std::optional<DpAttentionConfig> dp_;
  const SpeculativeDpStep* dp_step_ = nullptr;
  LinearParallelGroup attention_parallel_;
  std::function<at::Tensor(const at::Tensor&, const ForwardBatch&)> dp_head_;
  std::shared_ptr<RequestToTokenPool> requests_;
  std::int64_t graph_request_capacity_ = 0;
  std::shared_ptr<DSATokenToKVPool> pool_;
  std::shared_ptr<FlashAttentionOps> attention_;
  std::optional<DsaAttentionOptions> attention_options_;
  std::shared_ptr<TopkV2Ops> topk_;
  Operation embed_, head_;
  std::unique_ptr<QuantizationConfig> quant_;
  std::unique_ptr<AutotuneTable> tuning_;
  std::unique_ptr<VocabParallelEmbedding> embedding_;
  std::unique_ptr<ParallelLMHead> head_module_;
  ModelWeights weights_;
  std::unique_ptr<Glm5NextNextNModel> model_;
  std::unique_ptr<AttentionBackend> extend_backend_;
  std::vector<std::unique_ptr<AttentionBackend>> decode_backends_;
  std::vector<std::int64_t> lengths_, mapped_;
  at::Tensor topk_rows_, topk_last_;
  bool loaded_ = false;
};
}  // namespace qvac_grid
