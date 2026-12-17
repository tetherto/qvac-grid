#pragma once

#include "qvac_grid/layers/attention/dsa_indexer_kernels.h"
#include "qvac_grid/layers/norm/layer_norm.h"
#include <optional>

namespace qvac_grid {
class AttentionBackend;
class DSATokenToKVPool;
struct ForwardBatch;
struct DsaIndexerOptions {
  std::int64_t hidden_size = 0, q_lora_rank = 0, n_heads = 0, head_dim = 0;
  std::int64_t pool_size = 0, block_size = 128;
  // The pooled indexer uses scale_fmt="ue8m0".
  // Apply the same rounding to both query quantization and compressed keys.
  bool round_scale = true;
  std::int64_t index_topk = 0;
  std::optional<double> mem_fraction_static;
};
struct DsaIndexerProjection {
  at::Tensor query, key, gate_score, head_weights, q_fp8, q_scale, logits_weights;
};
// The indexer's NoPE projections. Weights register with the shared loaders;
// model-selected quantization is resolved per linear, never per family.
// Keys stay unrotated until the pool's fused compression/write operation.
class DsaIndexerKPool final {
 public:
  DsaIndexerKPool(ModelWeights&, const std::string& prefix, DsaIndexerOptions,
      LinearOptions, const PackageKernels&);
  DsaIndexerProjection project(const at::Tensor& q_lora, const at::Tensor& hidden) const;
  // Ordinary decode / sparse extend. Persistent cache/tails stay in the
  // DSATokenToKVPool; schedules and ragged scratch belong to the attention
  // backend's per-forward metadata.
  at::Tensor forward(const at::Tensor& q_lora, const at::Tensor& hidden,
      std::int64_t layer_id, ForwardBatch&, AttentionBackend&,
      DSATokenToKVPool&, TopkV2Ops&, bool return_indices = true) const;
  const at::Tensor& compression_ape() const { return ape_; }
 private:
  at::Tensor forward_impl(const at::Tensor&, const at::Tensor&, std::int64_t,
      ForwardBatch&, AttentionBackend&, DSATokenToKVPool&, TopkV2Ops&, bool) const;
  DsaIndexerOptions options_;
  const PackageKernels& kernels_;
  ReplicatedLinear wq_b_, wk_, weights_proj_;
  LayerNorm k_norm_;
  at::Tensor gate_, ape_;
};

// The DSA indexer over unpooled per-token FP8 index keys (DeepSeek V3.2 and
// GLM-5 layout) with interleaved indexer RoPE: fused K norm/RoPE/quant/store,
// fused Q RoPE/quant/head gate (no Hadamard), DeepGEMM paged MQA logits with
// the top-k v2 page transform for decode/verify, ragged MQA logits with
// fast_topk_transform_fused for prefill, and the k-only short-prefill path.
// Projections stay with the model, which owns their quantization; the model
// also decides which layers own an indexer (dsa_layer_skips_topk) and reuses
// the previous layer's indices on shared layers.
struct DsaIndexerConfig {
  std::int64_t n_heads = 0;      // index_n_heads (replicated across TP ranks)
  std::int64_t head_dim = 128;   // index_head_dim
  std::int64_t rope_head_dim = 64;
  std::int64_t index_topk = 0;
  double k_norm_eps = 1e-6;
  bool use_pdl = true;           // programmatic dependent launch, from the adapter
  bool rope_interleave = true;   // indexer_rope_interleave
  std::optional<double> mem_fraction_static;
};
struct DsaIndexerInputs {
  at::Tensor query;    // wq_b(q_lora): BF16 [tokens, n_heads, head_dim], contiguous
  at::Tensor key;      // wk(x): BF16 [tokens, head_dim], unit column stride
  at::Tensor weights;  // weights_proj(x): BF16 [tokens, n_heads], unit column stride
};
class DsaIndexer final {
 public:
  // k_norm weight/bias: FP32 [head_dim] (the indexer LayerNorm).
  // cos_sin_cache: FP32 [max_position, rope_head_dim], cos then sin halves,
  // the indexer rotary embedding's cache.
  DsaIndexer(DsaIndexerConfig, at::Tensor k_norm_weight, at::Tensor k_norm_bias,
      at::Tensor cos_sin_cache, const PackageKernels&);
  // Writes this layer's keys and returns the physical top-k indices
  // [tokens, index_topk] (-1 padded) the DSA backend consumes, or an
  // undefined tensor when return_indices is false (MHA prefill).
  at::Tensor forward(const DsaIndexerInputs&, const at::Tensor& positions,
      std::int64_t layer_id, ForwardBatch&, AttentionBackend&, DSATokenToKVPool&,
      TopkV2Ops&, bool return_indices = true) const;
  // Indexer softmax_scale * n_heads**-0.5, the fused Q gate's weight scale.
  double head_gate_scale() const;
 private:
  at::Tensor forward_impl(const DsaIndexerInputs&, const at::Tensor& positions,
      std::int64_t layer_id, ForwardBatch&, AttentionBackend&, DSATokenToKVPool&,
      TopkV2Ops&, bool return_indices) const;
  void store_keys(const at::Tensor& key, const at::Tensor& positions,
      const at::Tensor& locations, std::int64_t layer_id, DSATokenToKVPool&) const;
  DsaIndexerConfig config_;
  at::Tensor norm_weight_, norm_bias_, cos_sin_;
  const PackageKernels& kernels_;
};
}  // namespace qvac_grid
