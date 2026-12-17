#pragma once

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_model.h"
#include "qvac_grid/speculative/speculative_model.h"

#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {

class AttentionBackend;
class DSATokenToKVPool;
class PackageKernels;
class RequestToTokenPool;

// GlmMoeDsaForCausalLMNextN (DeepseekModelNextN) on the shared EAGLE worker.
// The NEXTN layer loads from the target checkpoint (model.layers.<L>); the
// embedding and LM head are the target's. Its one-layer DSA pool (latent rows
// and unpooled index keys of layer 0) shares the target's token slots and
// request table. DECODE steps of the proposal chain and DRAFT_EXTEND_V2 over
// the verified window run eagerly or from the EAGLE worker's CUDA graphs;
// EXTEND (prefill) is eager. Each phase has its own DSA backend with
// full-context (device-length) metadata.
class GlmMoeDsaDraftModel final : public SpeculativeDraftModel {
 public:
  // Builds the loaded NEXTN module (GlmMoeDsaParameters with nextn, checkpoint
  // load, GlmMoeDsaNextN over the target). Called once, by load_weights.
  using Load = std::function<std::unique_ptr<GlmMoeDsaNextN>()>;
  // Target LM head over normalized rows (GlmMoeDsaModel::head_logits).
  using Head = std::function<at::Tensor(const at::Tensor&)>;
  // Attention DP: the target LM head over rows whose DP logprob counts are
  // the synchronized batch's (GlmMoeDsaModel::dp_head_logits).
  using DpHead = std::function<at::Tensor(const at::Tensor&, const ForwardBatch&)>;
  GlmMoeDsaDraftModel(Load load, Head head, GlmMoeDsaAttentionSettings settings,
                      std::shared_ptr<PackageKernels> kernels, at::Device device,
                      std::int64_t hidden_size, std::int64_t width,
                      std::optional<DpAttentionConfig> dp = std::nullopt, DpHead dp_head = {});
  ~GlmMoeDsaDraftModel() override;

  SpeculativeAlgorithm algorithm() const noexcept override { return SpeculativeAlgorithm::EAGLE; }
  std::string_view architecture() const noexcept override { return "GlmMoeDsaForCausalLMNextN"; }
  SpeculativeDraftCapabilities capabilities() const noexcept override {
    return {true, false, true, settings_.index_share_for_mtp_iteration};
  }
  void load_weights() override;
  // Attention DP: the synchronized round of the next phases (null after);
  // eager phases pad to their MLP-synchronized rows, idle shards run
  // forward_idle so every collective matches its peers'.
  void set_dp_step(const SpeculativeDpStep* step) override;
  void forward_idle(ForwardMode phase, std::int64_t width, AttentionBackend&) override;
  // Resolved backend settings (query capacity, shared TRT-LLM workspace),
  // before pool binding.
  void set_attention_settings(GlmMoeDsaAttentionSettings settings);
  void bind_memory_pool(std::shared_ptr<RequestToTokenPool>, std::shared_ptr<DSATokenToKVPool>) override;
  [[nodiscard]] std::int64_t omitted_resident_bytes() const;
  [[nodiscard]] std::int64_t hidden_size() const noexcept { return hidden_size_; }

  bool begin_sequence(std::int64_t) override;
  bool reserve_sequence(std::int64_t, std::int64_t) override;
  void truncate_sequence(std::int64_t, std::int64_t) override;
  void end_sequence(std::int64_t) override;
  std::int64_t sequence_length(std::int64_t) const override;
  void begin_external_sequence(std::int64_t, std::int64_t) override;
  void assign_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override;

  SpeculativeDraftOutput prefill(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::int64_t) override;
  SpeculativeDraftOutput prefill_batch(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      std::span<const std::int64_t>, std::span<const std::int64_t>, std::span<const std::int32_t>,
      const at::Tensor& input_embeds = {}) override;
  SpeculativeDraftOutput decode(const at::Tensor&, const at::Tensor&, const at::Tensor&, std::int64_t,
                                bool = false) override;
  SpeculativeDraftOutput decode_batch(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                      const at::Tensor&) override;
  SpeculativeDraftOutput decode_graph(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                      const at::Tensor&, const SpeculativeStepState* = nullptr) override;
  at::Tensor draft_graph(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
                         const SpeculativeStepState&, std::size_t, std::span<ForwardBatch>) override;
  AttentionBackend& draft_attention_backend(std::size_t, std::size_t) override;
  AttentionBackend& draft_extend_attention_backend() override;
  SpeculativeStepState step_state() const override;
  SpeculativeStepState step_state_rows() const override;
  SpeculativeDraftOutput extend_graph(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                                      const at::Tensor&, const at::Tensor&, ForwardBatch&) override;
  // EAGLEDraft{,Extend}CudaGraphRunner's fixed DECODE / DRAFT_EXTEND_V2
  // metadata over device lengths (ModelRunner::draft_graph_batch).
  ForwardBatch graph_batch(ForwardMode, const at::Tensor& positions, const at::Tensor& slots,
                           const at::Tensor& select) const override;
  [[nodiscard]] std::int64_t graph_request_capacity() const noexcept { return graph_request_capacity_; }

 private:
  SpeculativeDraftOutput forward(ForwardBatch&, const at::Tensor& ids, const at::Tensor& hidden,
                                 AttentionBackend&, const at::Tensor& carry = {},
                                 const at::Tensor& select = {});
  SpeculativeDraftOutput forward_dp(ForwardBatch&, const at::Tensor& ids, const at::Tensor& hidden,
                                    AttentionBackend&, const at::Tensor& carry, const at::Tensor& select);
  std::unique_ptr<AttentionBackend> make_backend();
  std::size_t slot_index(std::int64_t) const;

  Load load_;
  Head head_;
  GlmMoeDsaAttentionSettings settings_;
  std::shared_ptr<PackageKernels> kernels_;
  at::Device device_;
  std::int64_t hidden_size_, width_;
  std::optional<DpAttentionConfig> dp_;
  DpHead dp_head_;
  const SpeculativeDpStep* dp_step_ = nullptr;
  std::unique_ptr<GlmMoeDsaNextN> nextn_;
  std::shared_ptr<RequestToTokenPool> requests_;
  std::shared_ptr<DSATokenToKVPool> pool_;
  std::int64_t graph_request_capacity_ = 0;
  std::unique_ptr<AttentionBackend> extend_backend_;
  std::vector<std::unique_ptr<AttentionBackend>> decode_backends_;
  std::vector<std::int64_t> lengths_, mapped_;
  // index_share_for_mtp_iteration carry: every row of the last forward, and
  // its selected (last) rows.
  at::Tensor topk_rows_, topk_last_;
};

}  // namespace qvac_grid
