#pragma once

#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/model_executor/forward_batch.h"

#include "qvac_grid/model_executor/piecewise_cuda_graph.h"
#include "qvac_grid/layers/rotary_embedding.h"

#include "qvac_grid/layers/attention/flashinfer_paged_attention.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/layers/attention/triton_paged_attention.h"

#include <ATen/ATen.h>

#include <memory>
#include <string>
#include <vector>

namespace qvac_grid {

class AttentionBackend;

// Per-forward inputs of every full-attention layer.
struct FullAttentionBatch {
  AttentionBackend* backend = nullptr;
  bool piecewise_graph = false;
  bool decode = false;
  ForwardMode extend_mode = ForwardMode::EXTEND;
  std::int64_t num_tokens = 0;
  // int64 [width] for scalar RoPE, or [3, width] for M-RoPE, with
  // width >= num_tokens and contiguous token positions.
  at::Tensor positions;
  at::Tensor out_cache_loc;  // int64 [num_tokens]: KV slot of each token
  at::Tensor qo_indptr, kv_indptr, kv_indices, kv_last_page_len;  // int32
  const FlashInferPagedAttention* flashinfer = nullptr;
  const TritonPagedAttention* triton = nullptr;
};

struct FullAttentionConfig {
  std::int64_t num_heads = 0;
  std::int64_t num_kv_heads = 0;
  std::int64_t head_dim = 0;
  std::int64_t rotary_dim = 0;
  double rms_norm_eps = 1e-6;
  bool output_gate = true;
  std::int64_t hidden_size = 0;
};

// Qwen3.5 attention with gated output on CUDA:
// qkv_proj -> _fused_qk_rmsnorm_rope_gate_kernel (Gemma q/k norm, partial
// NeoX M-RoPE, gate de-interleave) -> FP8 KV write (k/v divided by their
// scales in place, cast to e4m3, store_cache) -> FlashInfer paged attention
// -> _fused_sigmoid_mul_kernel (in place) -> o_proj.
class GatedFullAttention final {
 public:
  GatedFullAttention(ModelWeights& weights, const QuantizationConfig* quant_config,
                     const std::string& prefix, FullAttentionConfig config,
                     std::shared_ptr<const RotaryEmbedding> rope, const PackageKernels& kernels,
                     const AutotuneTable& tuning, const at::Device& device,
                     std::int64_t tp_rank = 0, std::int64_t tp_size = 1);

  // hidden [T, H] bf16; k_cache/v_cache [slots, page, Hkv, D] e4m3.
  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden, const FullAttentionBatch& batch,
                                   const at::Tensor& k_cache, const at::Tensor& v_cache) const;

  void set_piecewise_pool(const std::shared_ptr<PiecewiseGraphPool>& pool) {
    input_graph_.set_pool(pool); output_graph_.set_pool(pool);
  }
  std::uint64_t piecewise_replays() const { return input_graph_.replays() + output_graph_.replays(); }

  // Stages, for fixtures: attention core output before the gate.
  struct Stages {
    at::Tensor qkv, attention, gated, output;
  };
  [[nodiscard]] Stages forward_stages(const at::Tensor& hidden, const FullAttentionBatch& batch,
                                      const at::Tensor& k_cache, const at::Tensor& v_cache,
                                      bool retain_attention = true) const;

 public:
  void set_layer_id(std::int64_t id) { layer_id_ = id; }
 private:
  std::int64_t layer_id_ = 0;
  mutable PiecewiseCudaGraph input_graph_, output_graph_;
  const PackageKernels& kernels_;
  FullAttentionConfig config_;
  std::shared_ptr<const RotaryEmbedding> rope_;
  QKVParallelLinear qkv_proj_;
  RowParallelLinear o_proj_;
  at::Tensor rope_axis_map_;
  at::Tensor q_norm_weight_;
  at::Tensor k_norm_weight_;
  at::Tensor q_shifted_norm_weight_;
  at::Tensor k_shifted_norm_weight_;
  // KV scales: 1.0 when the checkpoint stores none.
  at::Tensor k_scale_;
  at::Tensor v_scale_;
  double k_scale_value_ = 1.0;
  double v_scale_value_ = 1.0;
  double sm_scale_ = 0.0;
};

}  // namespace qvac_grid
