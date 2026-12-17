#pragma once

#include "qvac_grid/models/dflash/dflash_components.h"
#include "qvac_grid/speculative/dflash_utils.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/norm/gemma_rms_norm.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/fused_kv_materialize.h"
#include "qvac_grid/speculative/dflash_model_hooks.h"

namespace qvac_grid {

// Model-owned metadata of the DFLASH draft. No target architecture or hardware
// defaults belong here. This model is not yet registered for serving.
struct DFlashModelConfig {
  json::Value hf_config;
  DFlashDraftConfig draft;
  std::int64_t hidden_size, intermediate_size, num_layers, vocab_size;
  std::int64_t num_heads, num_kv_heads, head_dim;
  double norm_eps;
  bool attention_bias, use_gemma_norm;
  std::string hidden_act;
  double swiglu_alpha = 1.0, swiglu_limit = 0.0;
  RotaryEmbeddingOptions rope;
  static DFlashModelConfig from_json(const json::Value&);
  std::pair<std::int64_t, AttentionType> attention_params(std::int64_t layer) const;
};

// Selects the model-owned norm class (Gemma or plain RMSNorm). Persistent
// weights and residual kernels are prepared before capture by the existing norm
// modules.
class DFlashNorm final {
 public:
  DFlashNorm(ModelWeights&, const std::string&, std::int64_t width,
      const DFlashModelConfig&, const LinearOptions&, bool residual);
  at::Tensor forward(const at::Tensor&) const;
  void forward_residual(at::Tensor&, at::Tensor&) const;
 private:
  std::unique_ptr<RMSNorm> plain_;
  std::unique_ptr<GemmaRmsNorm> gemma_;
};

class DFlashAttention final : public DFlashContextAttention {
 public:
  DFlashAttention(ModelWeights&, const std::string&, const DFlashModelConfig&,
      std::int64_t layer, LinearOptions);
  at::Tensor forward(const at::Tensor& positions, const at::Tensor& hidden,
      ForwardBatch&) const;
  std::pair<at::Tensor, at::Tensor> kv_proj_only(const at::Tensor&) const override;
  at::Tensor apply_k_norm(const at::Tensor&) const override;
  at::Tensor apply_k_rope(const at::Tensor& positions, at::Tensor k) const override;
  // The worker's fused-context eligibility; absence selects its sequential
  // path.
  std::optional<FusedKVMaterializeLayer> fused_context_kv_layer() const override;
  const RadixAttention& descriptor() const override { return attn_; }
  const RotaryEmbedding& rotary() const { return *rope_; }
 private:
  const PackageKernels& kernels_;
  std::int64_t head_dim_, q_size_, kv_size_;
  double eps_;
  std::optional<double> v_scale_;
  QKVParallelLinear qkv_proj_;
  RowParallelLinear o_proj_;
  std::unique_ptr<DFlashNorm> q_norm_, k_norm_;
  at::Tensor q_weight_, k_weight_;
  std::shared_ptr<RotaryEmbedding> rope_;
  RadixAttention attn_;
};

class DFlashMLP final {
 public:
  DFlashMLP(ModelWeights&, const std::string&, const DFlashModelConfig&, LinearOptions);
  at::Tensor forward(const at::Tensor&) const;
 private:
  const PackageKernels& kernels_;
  MergedColumnParallelLinear gate_up_proj_;
  RowParallelLinear down_proj_;
  std::string activation_;
  double alpha_, limit_;
};

class DFlashDecoderLayer final {
 public:
  DFlashDecoderLayer(ModelWeights&, const std::string&, const DFlashModelConfig&,
      std::int64_t layer, LinearOptions);
  // Grouped convolution is materialized here, not deferred to a following
  // layer.
  std::pair<at::Tensor, at::Tensor> forward(const at::Tensor& positions,
      at::Tensor hidden, ForwardBatch&, at::Tensor residual) const;
  void set_block_size(std::int64_t);
  DFlashAttention self_attn;
 private:
  DFlashNorm input_layernorm_, post_attention_layernorm_;
  DFlashMLP mlp_;
  std::unique_ptr<DFlashGroupedConv> attention_conv_, mlp_conv_;
};

class DFlashDraftModel : public DFlashModelHooks {
 public:
  DFlashDraftModel(const DFlashModelConfig&, LinearOptions);
  virtual ~DFlashDraftModel() = default;
  at::Tensor forward(const at::Tensor& positions, ForwardBatch&,
      const at::Tensor& input_embeds) const;
  at::Tensor project_target_hidden(const at::Tensor&) const override;
  std::pair<std::int64_t, at::ScalarType> input_embedding_geometry() const override {
    return {config_.hidden_size, fc_.scalar_type()};
  }
  std::size_t context_layer_count() const override { return layers_.size(); }
  const DFlashContextAttention& context_attention(std::size_t i) const override { return layers_.at(i)->self_attn; }
  void set_block_size(std::int64_t) override;
  void load_weights(TorchCheckpoint&);
  // Shared loaders register tensors with this model-owned collection.
  ModelWeights& weights() { return weights_; }
  const std::vector<std::unique_ptr<DFlashDecoderLayer>>& layers() const { return layers_; }
 protected:
  const PackageKernels& kernels_;
  DFlashModelConfig config_;
  ModelWeights weights_;
  std::vector<std::unique_ptr<DFlashDecoderLayer>> layers_;
  std::unique_ptr<DFlashNorm> norm_, hidden_norm_;
  at::Tensor fc_;
};

class DFlash2DraftModel final : public DFlashDraftModel, public DFlashSelectorHooks {
 public:
  DFlash2DraftModel(const DFlashModelConfig&, LinearOptions);
  void bind_lm_head(const ParallelLMHead&, bool use_quant_head,
      DFlashCandidateGather gather = {}, const Bf16GemmDispatcher* dense_gemm = nullptr);
  void bind_target_lm_head(const ParallelLMHead& head, bool use_quant_head,
      const std::function<at::Tensor(const at::Tensor&)>& gather) override {
    bind_lm_head(head, use_quant_head, gather);
  }
  std::pair<at::Tensor, at::Tensor> compute_candidates(const at::Tensor&) override;
  std::int64_t selector_top_k() const override { return selector_->top_k(); }
  at::Tensor build_selector_lattice(const at::Tensor& ids, const at::Tensor& unary,
      const at::Tensor& hidden, const at::Tensor& anchors) const override {
    return selector_->build_lattice(ids, unary, hidden, anchors);
  }
  std::pair<at::Tensor, at::Tensor> sample_selector_path(const at::Tensor& ids,
      const at::Tensor& scores, const at::Tensor& uniforms, const at::Tensor& temperatures,
      const at::Tensor& greedy) const override {
    return selector_->sample_path(ids, scores, uniforms, temperatures, greedy);
  }
  CandidateSelector& candidate_selector() { return *selector_; }
 private:
  std::int64_t tp_size_;
  std::unique_ptr<CandidateSelector> selector_;
  RadixTopK topk_;
  const ParallelLMHead* lm_head_ = nullptr;
  bool use_quant_head_ = false;
  DFlashCandidateGather gather_;
  const Bf16GemmDispatcher* dense_gemm_ = nullptr;
};
}  // namespace qvac_grid
