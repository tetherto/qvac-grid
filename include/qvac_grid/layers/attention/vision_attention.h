#pragma once

#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include <functional>
#include <string_view>

namespace qvac_grid {

// The encoder prepares metadata once, outside capture; every block reuses it.
// No KV cache or causal mask is involved.
struct VisionAttentionMetadata {
  at::Tensor cu_seqlens, seq_lens;
  std::int64_t max_seqlen = 0;
};
VisionAttentionMetadata prepare_vision_attention_metadata(
    const std::vector<std::int32_t>& cu_seqlens, const at::Device&);

// RowParallelLinear and VocabParallelEmbedding return local contributions in
// native. The model supplies its existing TP collective, never another group.
using VisionReduce = std::function<at::Tensor(at::Tensor)>;
// Custom position-embedding applier. The model owns the rotary
// layout/arithmetic; the attention component still owns QKV and FA dispatch.
using VisionPositionApplier = std::function<std::pair<at::Tensor,at::Tensor>(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&)>;

// The varlen self-attention VisionAttention runs on [tokens, heads, dim]
// Q/K/V over prepared metadata. Construct one with
// make_vision_attention_backend (vision_attention_backend.h).
class VisionQkvBackend {
 public:
  virtual ~VisionQkvBackend() = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual at::Tensor forward(const at::Tensor& q, const at::Tensor& k,
      const at::Tensor& v, const VisionAttentionMetadata&, double softmax_scale) const = 0;
};

struct VisionAttentionOptions {
  bool qkv_bias = true;
  bool proj_bias = true;
  bool qk_normalization_by_head_size = false;
  double layer_norm_eps = 1e-6;
  VisionPositionApplier position_applier;
};

class VisionAttention {
 public:
  // CPU BF16 construction registers all storage, including replicated
  // <prefix>.{q,k}_norm.weight [head_dim], in ModelWeights without kernels.
  // CPU is weight-only: forward requires CUDA; normalized CUDA construction
  // still requires LinearOptions.kernels and prepares RMSNorm before capture.
  VisionAttention(ModelWeights&, std::int64_t embed_dim, std::int64_t heads,
      std::int64_t kv_heads, std::int64_t head_dim, LinearOptions,
      const std::string& prefix, VisionAttentionOptions = {});
  at::Tensor forward(const at::Tensor&, const VisionAttentionMetadata&,
      const at::Tensor& cos, const at::Tensor& sin,
      const VisionQkvBackend&, const VisionReduce&) const;
  // The packaged FA3 ("fa3") backend over already-loaded operators.
  at::Tensor forward(const at::Tensor&, const VisionAttentionMetadata&,
      const at::Tensor& cos, const at::Tensor& sin,
      const FlashAttentionOps&, const VisionReduce&) const;
 private:
  std::int64_t heads_, kv_heads_, head_dim_;
  QKVParallelLinear qkv_proj_;
  RowParallelLinear proj_;
  std::unique_ptr<RMSNorm> q_norm_, k_norm_;
  VisionPositionApplier position_applier_;
};
}  // namespace qvac_grid
