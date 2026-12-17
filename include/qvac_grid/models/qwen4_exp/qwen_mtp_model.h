#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_mtp_model.h"
#include "qvac_grid/mem_cache/paged_sequence_allocator.h"
#include "qvac_grid/models/qwen4_exp/qwen_decoder_layer.h"
#include "qvac_grid/models/qwen4_exp/qwen_dp_rows.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_text_model.h"
#include "qvac_grid/speculative/speculative_model.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;
class GemmaRmsNorm;
class ModelRunner;

// Embedded Qwen4-Exp one-layer MTP model. It shares the target embedding and
// LM head, but owns its draft QSA cache and all mtp.* checkpoint parameters.
class QwenMtpModel final : public Qwen3_5ForCausalLMMTP<QwenDecoderLayerDecode>,
                           public SpeculativeDraftModel,
                           private PrefillCudaGraphModel {
public:
  QwenMtpModel(TorchCheckpoint &checkpoint, const QwenModelConfig &config,
               const QwenKernelArtifacts &artifacts, std::vector<int> devices,
               std::int64_t state_slots, std::int64_t max_sequence_length,
               std::shared_ptr<NcclGroup> group,
               QwenTextModelDecode &target_model, std::int64_t max_prefill_tokens,
               std::int64_t verify_width,
               // Attention DP in the target's layout: the target's worker-owned
               // DP state; QSA partitions over its attention-TP group.
               const QwenDpAttention *dp = nullptr);
  ~QwenMtpModel() override;
  // Under attention DP: the synchronized round of the draft forwards launched
  // next; an idle shard joins each forward's exchanges.
  void set_dp_step(const SpeculativeDpStep *step) override;
  void forward_idle(ForwardMode mode, std::int64_t width, AttentionBackend &) override;

  // Allocate the draft KV pool only after target and draft weights have been
  // included in the free-memory profile.
  [[nodiscard]] std::int64_t sequence_capacity() const noexcept { return max_sequence_length_; }
  void attach_runner(ModelRunner& runner, std::size_t draft_tokens);
  void load_weights() override;
  void bind_paged_memory_pools(
      const std::vector<std::shared_ptr<PagedAttentionKvPool>>& kv,
      const std::vector<std::shared_ptr<MambaStatePool>>& state) override;
  // The draft runner's breakable prefill graphs, captured by its
  // init_cuda_graphs after the target's; `pool` is the graph memory pool
  // shared with the target's prefill graphs (one global pool).
  void configure_prefill_graphs(std::vector<std::int64_t> buckets,
                                std::int64_t max_live_tokens,
                                c10::MempoolId_t pool);
  [[nodiscard]] CudaGraphInit cuda_graph_init() override;
  void release_prefill_graphs();

  [[nodiscard]] SpeculativeAlgorithm algorithm() const noexcept override {
    return SpeculativeAlgorithm::EAGLE;
  }
  [[nodiscard]] std::string_view architecture() const noexcept override {
    return "Qwen4ExpForCausalLMMTP";
  }
  [[nodiscard]] SpeculativeDraftCapabilities
  capabilities() const noexcept override {
    return {.batch_decode = true,
            .cuda_graph = true,
            .draft_extend = true,
            .reusable_step_state = true};
  }

  [[nodiscard]] bool begin_sequence(std::int64_t state_slot) override;
  [[nodiscard]] bool reserve_sequence(std::int64_t state_slot,
                                      std::int64_t target_length) override;
  void truncate_sequence(std::int64_t state_slot,
                         std::int64_t target_length) override;
  void end_sequence(std::int64_t state_slot) override;
  void begin_external_sequence(std::int64_t state_slot,
                               std::int64_t prefix_length) override;
  void assign_locations(std::int64_t state_slot, std::int64_t start,
                        std::span<const std::int32_t> locations) override;
  [[nodiscard]] std::int64_t
  sequence_length(std::int64_t state_slot) const override;

  [[nodiscard]] SpeculativeDraftOutput
  prefill(const at::Tensor &token_ids, const at::Tensor &positions,
          const at::Tensor &target_hidden_states,
          std::int64_t state_slot) override;
  [[nodiscard]] SpeculativeDraftOutput
  prefill_batch(const at::Tensor &token_ids, const at::Tensor &positions,
                const at::Tensor &target_hidden_states,
                std::span<const std::int64_t> state_slots,
                std::span<const std::int64_t> starts,
                std::span<const std::int32_t> lengths,
                const at::Tensor &input_embeds = {}) override;
  [[nodiscard]] SpeculativeDraftOutput
  decode(const at::Tensor &token_ids, const at::Tensor &positions,
         const at::Tensor &target_hidden_states, std::int64_t state_slot,
         bool reuse_sparse_indices = false) override;
  [[nodiscard]] SpeculativeDraftOutput
  decode_batch(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &target_hidden_states,
               const at::Tensor &state_indices) override;
  [[nodiscard]] SpeculativeDraftOutput
  decode_graph(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &target_hidden_states,
               const at::Tensor &state_indices,
               const SpeculativeStepState *reused_qsa_selected_tokens =
                   nullptr) override;
  [[nodiscard]] at::Tensor draft_graph(
      const at::Tensor &seed_token, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_indices,
      const SpeculativeStepState &seed_step_state,
      std::size_t num_draft_tokens, std::span<ForwardBatch> attention_batches) override;
  [[nodiscard]] AttentionBackend& draft_attention_backend(
      std::size_t step, std::size_t num_draft_tokens) override;
  [[nodiscard]] AttentionBackend& draft_extend_attention_backend() override {
    return *attention_backend_;
  }
  [[nodiscard]] SpeculativeStepState step_state() const override;
  [[nodiscard]] SpeculativeStepState step_state_rows() const override;
  [[nodiscard]] SpeculativeDraftOutput
  extend_graph(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &target_hidden_states,
               const at::Tensor &state_indices,
               const at::Tensor &select_index, ForwardBatch& attention_batch) override;

private:
  QwenWeightRegistries weight_parameters_;
  void load_weights(TorchCheckpoint &checkpoint);
  // One sequence's draft extend; `input_embeds` (optional) replaces the
  // token embedding and runs eagerly.
  [[nodiscard]] SpeculativeDraftOutput
  prefill_sequence(const at::Tensor &token_ids, const at::Tensor &positions,
                   const at::Tensor &target_hidden_states, std::int64_t state_slot,
                   const at::Tensor &input_embeds);
  void capture_prefill_shape(std::int64_t padded, std::int64_t live) override;
  void finish_prefill_capture() override;
  [[nodiscard]] std::vector<at::Tensor> run_breakable_prefill(
      const at::Tensor &ids, const at::Tensor &positions,
      const at::Tensor &target_hidden, const QwenPackedPrefillMetadata &metadata,
      std::int64_t padded, bool capture_scratch = false);

  class DraftTopk1;
  // `input_embeds` ([tokens, hidden], optional) replaces the token
  // embedding: the rotated target embeddings of an image prefill.
  template <class ModelForward>
  [[nodiscard]] auto forward_mtp(const at::Tensor &token_ids,
                                 const at::Tensor &target_hidden_states,
                                 ModelForward &&model_forward,
                                 const at::Tensor &input_embeds = {}) const {
    if (target_hidden_states.dim() != 2 ||
        target_hidden_states.size(0) != token_ids.size(0) ||
        target_hidden_states.size(1) != config_.hc_count * config_.hidden_size)
      throw std::invalid_argument("invalid MTP target hidden states");
    return forward(token_ids,
                         target_hidden_states,
                         std::forward<ModelForward>(model_forward), input_embeds);
  }
  [[nodiscard]] SpeculativeDraftOutput decode_graph_with_backend(
      const at::Tensor& token_ids, const at::Tensor& positions,
      const at::Tensor& target_hidden_states, const at::Tensor& state_indices,
      const SpeculativeStepState* reused_qsa_selected_tokens,
      QsaAttnBackend& backend, ForwardBatch* prepared_batch = nullptr);
  [[nodiscard]] SpeculativeDraftOutput
  finish(std::vector<at::Tensor> branches,
         const at::Tensor &select_index = {}) const;
  // The DP rows of the draft forward in flight (null outside attention DP).
  class DpForward;
  void capture_sparse_indices(std::int64_t state_slot,
                              const at::Tensor &positions);
  void capture_sparse_indices_batch(const at::Tensor &state_indices,
                                    const at::Tensor &positions);
  [[nodiscard]] std::vector<at::Tensor>
  reusable_sparse_indices(std::int64_t state_slot,
                          const at::Tensor &positions) const;

  QwenModelConfig config_;
  QwenTextModelDecode *target_ = nullptr;
  const QwenDpAttention *dp_ = nullptr;
  const SpeculativeDpStep *dp_step_ = nullptr;
  const QwenDpRows *dp_rows_ = nullptr;
  bool dp_select_first_ = false;
  std::vector<int> devices_;
  std::int64_t state_slots_ = 0;
  std::int64_t max_sequence_length_ = 0;
  std::shared_ptr<NcclGroup> group_;
  std::unique_ptr<DraftTopk1> draft_topk1_;
  std::vector<std::shared_ptr<PagedAttentionKvPool>> kv_pools_;
  std::vector<std::unique_ptr<PagedSequenceAllocator>> kv_allocators_;
  std::vector<std::vector<std::optional<PagedSequenceAllocation>>> allocations_;
  std::vector<std::vector<at::Tensor>> shared_sparse_indices_;
  std::vector<std::int64_t> shared_sparse_capture_lengths_;
  ModelRunner* runner_ = nullptr;
  TorchCheckpoint* checkpoint_ = nullptr;
  AttentionBackend* attention_backend_ = nullptr;
  QsaAttnBackend* qsa_backend_ = nullptr;
  QwenPrefillBatch prefill_batch_;
  PrefillCudaGraphRunner* prefill_graph_runner_ = nullptr;
  std::optional<CudaGraphInit::Prefill> pending_prefill_graphs_;
};

// Model-adapter factory. Generic speculative orchestration receives only the
// SpeculativeDraftModel contract; Qwen-specific construction stays here.
[[nodiscard]] std::unique_ptr<QwenMtpModel>
make_qwen_speculative_draft_model(
    TorchCheckpoint &checkpoint, const QwenModelConfig &config,
    const QwenKernelArtifacts &artifacts, std::vector<int> devices,
    std::int64_t state_slots, std::int64_t max_sequence_length,
    std::shared_ptr<NcclGroup> group, QwenTextModelDecode &target_model,
    std::int64_t max_prefill_tokens, std::int64_t verify_width,
    const QwenDpAttention *dp = nullptr);

} // namespace qvac_grid
