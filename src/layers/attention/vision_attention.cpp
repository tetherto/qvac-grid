#include "qvac_grid/layers/attention/vision_attention.h"
#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include <cmath>
#include <limits>

namespace qvac_grid {
namespace {
LinearOptions options(LinearOptions o, const std::string& prefix, bool bias) {
  o.prefix = prefix;
  o.bias = bias;
  o.skip_bias_add = false;
  return o;
}
std::int64_t local_heads(std::int64_t embed, std::int64_t heads,
    std::int64_t kv_heads, std::int64_t dim, const LinearOptions& o,
    const VisionAttentionOptions& v) {
  if (embed <= 0 || heads <= 0 || kv_heads <= 0 || dim <= 0 || dim % 2 ||
      heads % kv_heads || o.tp_group.world_size <= 0 || o.tp_group.rank_in_group < 0 ||
      o.tp_group.rank_in_group >= o.tp_group.world_size ||
      heads % o.tp_group.world_size || kv_heads % o.tp_group.world_size)
    throw std::invalid_argument("VisionAttention requires positive geometry, even head_dim and TP-divisible Q/KV heads");
  if (!std::isfinite(v.layer_norm_eps) || v.layer_norm_eps <= 0)
    throw std::invalid_argument("VisionAttention requires positive finite layer_norm_eps");
  if (v.qk_normalization_by_head_size &&
      (o.params_dtype != at::kBFloat16 ||
       (!o.device.is_cpu() && (!o.device.is_cuda() || !o.kernels))))
    throw std::invalid_argument("VisionAttention per-head RMSNorm requires BF16 CPU weight-only storage or CUDA with a kernel package");
  return heads / o.tp_group.world_size;
}
at::Tensor rotary(const at::Tensor& x, const at::Tensor& cos, const at::Tensor& sin) {
  // apply_rotary_pos_emb_native is compiled with FP fusion: the generated
  // kernel rounds rotate_half(x)*sin, then FMA(x, cos, that product), before
  // casting back. addcmul preserves this rounding using an ATen operator.
  const auto f = x.to(at::kFloat);
  const auto half = x.size(-1) / 2;
  const auto rotated = at::cat({-f.slice(-1, half), f.slice(-1, 0, half)}, -1);
  return at::addcmul(rotated * sin.unsqueeze(1).to(at::kFloat),
                    f, cos.unsqueeze(1).to(at::kFloat)).to(x.scalar_type());
}
}  // namespace

VisionAttentionMetadata prepare_vision_attention_metadata(
    const std::vector<std::int32_t>& cu, const at::Device& device) {
  if (cu.size() < 2 || cu.front() != 0)
    throw std::invalid_argument("vision cu_seqlens must start at zero and contain a sequence");
  std::int64_t maximum = 0;
  for (std::size_t i = 1; i < cu.size(); ++i) {
    if (cu[i] <= cu[i - 1]) throw std::invalid_argument("vision sequence lengths must be positive");
    maximum = std::max(maximum, std::int64_t(cu[i]) - cu[i - 1]);
  }
  auto ptr = at::tensor(cu, at::TensorOptions().dtype(at::kInt)).to(device);
  return {ptr, ptr.slice(0, 1) - ptr.slice(0, 0, -1), maximum};
}

VisionAttention::VisionAttention(ModelWeights& weights, std::int64_t embed,
    std::int64_t heads, std::int64_t kv_heads, std::int64_t dim, LinearOptions o,
    const std::string& prefix, VisionAttentionOptions v)
    : heads_(local_heads(embed, heads, kv_heads, dim, o, v)), kv_heads_(kv_heads / o.tp_group.world_size),
      head_dim_(dim),
      qkv_proj_(embed, dim, heads, kv_heads, options(o, prefix + ".qkv_proj", v.qkv_bias)),
      proj_(heads * dim, embed, options(o, prefix + ".proj", v.proj_bias), true, false),
      position_applier_(std::move(v.position_applier)) {
  weights.add(qkv_proj_, prefix + ".qkv_proj");
  weights.add(proj_, prefix + ".proj");
  if (v.qk_normalization_by_head_size) {
    if (o.device.is_cpu()) {
      // ModelWeights owns these replicated tensors and their default loaders.
      // Weight inspection/loading does not prepare or execute GPU kernels.
      for (const auto* name : {".q_norm.weight", ".k_norm.weight"}) {
        auto weight = at::empty({dim}, at::TensorOptions().device(o.device).dtype(o.params_dtype));
        weights.add(prefix + name, weight);
      }
    } else {
      q_norm_ = std::make_unique<RMSNorm>(weights, prefix + ".q_norm.weight", dim,
          v.layer_norm_eps, *o.kernels, o.device);
      k_norm_ = std::make_unique<RMSNorm>(weights, prefix + ".k_norm.weight", dim,
          v.layer_norm_eps, *o.kernels, o.device);
    }
  }
}

at::Tensor VisionAttention::forward(const at::Tensor& x,
    const VisionAttentionMetadata& metadata, const at::Tensor& cosine,
    const at::Tensor& sine, const FlashAttentionOps& ops, const VisionReduce& reduce) const {
  // Non-owning: the caller keeps the operators alive for this call.
  const VisionFlash3Attention backend(std::shared_ptr<const FlashAttentionOps>(
      std::shared_ptr<const void>(), &ops));
  return forward(x, metadata, cosine, sine, backend, reduce);
}

at::Tensor VisionAttention::forward(const at::Tensor& x,
    const VisionAttentionMetadata& metadata, const at::Tensor& cosine,
    const at::Tensor& sine, const VisionQkvBackend& backend, const VisionReduce& reduce) const {
  if (!x.is_cuda())
    throw std::invalid_argument("VisionAttention forward requires CUDA; CPU construction is weight-only");
  if (x.dim() < 2 || x.dim() > 3 || x.size(-1) != qkv_proj_.input_size() ||
      x.device() != qkv_proj_.device() || x.scalar_type() != qkv_proj_.params_dtype() ||
      !reduce)
    throw std::invalid_argument("VisionAttention expects matching input width/dtype/device and a TP reduction");
  const auto tokens = x.numel() / x.size(-1);
  if (cosine.dim() != 2 || sine.sizes() != cosine.sizes() || cosine.size(0) != tokens ||
      (cosine.size(1) != head_dim_ && cosine.size(1) * 2 != head_dim_) ||
      cosine.device() != x.device() || sine.device() != x.device() ||
      metadata.cu_seqlens.dim() != 1 || metadata.cu_seqlens.numel() < 2 ||
      metadata.cu_seqlens.scalar_type() != at::kInt || metadata.cu_seqlens.device() != x.device() ||
      metadata.max_seqlen <= 0)
    throw std::invalid_argument("VisionAttention expects token/head-sized rotary tables and prepared sequence metadata");
  const auto shape = x.sizes().vec();
  auto qkv = qkv_proj_.forward(x);
  const auto q_size = heads_ * head_dim_, kv_size = kv_heads_ * head_dim_;
  const auto chunks = qkv.split_with_sizes({q_size, kv_size, kv_size}, -1);
  // The backend consumes the original strided V view; rotary materializes Q and K.
  auto q = chunks[0].reshape({-1, heads_, head_dim_});
  auto k = chunks[1].reshape({-1, kv_heads_, head_dim_});
  auto v = chunks[2].reshape({-1, kv_heads_, head_dim_});
  if (q_norm_) {
    // Per-head Q/K norm: each row is one head, before RoPE.
    q = q_norm_->forward(q.reshape({-1, head_dim_})).view(q.sizes());
    k = k_norm_->forward(k.reshape({-1, head_dim_})).view(k.sizes());
  }
  if (position_applier_) {
    auto positioned = position_applier_(q, k, cosine, sine);
    q = std::move(positioned.first); k = std::move(positioned.second);
  } else {
    auto cos = cosine, sin = sine;
    if (cos.size(-1) * 2 == head_dim_) {
      cos = at::cat({cos, cos}, -1); sin = at::cat({sin, sin}, -1);
    }
    q = rotary(q, cos, sin); k = rotary(k, cos, sin);
  }
  auto out = backend.forward(q, k, v, metadata, 1.0 / std::sqrt(double(head_dim_)));
  auto projected_shape = shape; projected_shape.back() = q_size;
  out = reduce(proj_.forward(out.reshape(projected_shape)));
  return out;
}
}  // namespace qvac_grid
