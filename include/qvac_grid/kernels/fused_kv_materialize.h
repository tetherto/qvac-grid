#pragma once

#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace qvac_grid {
class PackageKernels;

// Borrowed layer views at the FusedKVMaterializeHelper construction boundary.
// The model/worker screens projection eligibility before constructing a helper.
struct FusedKVMaterializeLayer {
  at::Tensor qkv_weight, k_norm_weight;
  std::shared_ptr<RotaryEmbedding> rotary;
  std::int64_t q_size, num_kv_heads, head_dim;
  double eps;
};

// The launch arguments fused_norm_rope_stacked passes to the stacked
// norm/RoPE kernel (kv [tokens, layers, 2*kv_size], k/v [layers, tokens,
// heads, dim] views).
TritonLaunchArgs fused_norm_rope_stacked_args(const at::Tensor& kv,
    const at::Tensor& k_norm_weight, const at::Tensor& eps, const at::Tensor& table,
    const at::Tensor& positions, std::int64_t num_kv_heads, std::int64_t head_dim,
    std::int64_t rotary_dim, const at::Tensor& k_out, const at::Tensor& v_out);
// Keys of the launches materialize() makes over its growing workspace for
// writes of 1 to max_tokens tokens (int64 positions, fixed norm/eps/table).
std::vector<std::string> fused_norm_rope_stacked_warmup_keys(at::ScalarType dtype,
    std::int64_t layers, std::int64_t num_kv_heads, std::int64_t head_dim,
    std::int64_t rotary_dim, const at::Tensor& k_norm_weight, const at::Tensor& eps,
    const at::Tensor& table, std::int64_t max_tokens);
std::pair<at::Tensor, at::Tensor> fused_norm_rope_stacked(
    const PackageKernels&, const at::Tensor& kv, const at::Tensor& k_norm_weight,
    const at::Tensor& eps, const at::Tensor& table, const at::Tensor& positions,
    std::int64_t num_kv_heads, std::int64_t head_dim, std::int64_t rotary_dim,
    at::Tensor k_out = {}, at::Tensor v_out = {});

// One worker owns the helper; each writer consumes borrowed workspace views
// before the next materialize.
class FusedKVMaterializeHelper final {
 public:
  FusedKVMaterializeHelper(const PackageKernels&,
      std::span<const FusedKVMaterializeLayer>, std::shared_ptr<RotaryEmbedding>,
      std::int64_t num_kv_heads, std::int64_t head_dim, at::Device,
      std::optional<std::int64_t> max_position_hint = {});
  using WriteLayerKV = std::function<void(std::int64_t, const at::Tensor&, const at::Tensor&)>;
  void materialize(at::Tensor ctx_hidden, at::Tensor positions, const WriteLayerKV&);
  // Compiles materialize()'s run-time kernel specializations for writes of
  // up to max_tokens tokens, before serving.
  void prepare_kernels(std::int64_t max_tokens);
 private:
  at::Tensor ensure_rope_cache(std::int64_t max_position);
  void ensure_workspace(std::int64_t total_ctx, at::ScalarType);
  const PackageKernels& kernels_;
  std::shared_ptr<RotaryEmbedding> rotary_;
  std::int64_t num_kv_heads_, head_dim_, n_layers_, layer_out_dim_, rotary_dim_;
  at::Device device_;
  std::optional<std::int64_t> max_position_hint_;
  std::int64_t reserved_rope_cache_len_, workspace_capacity_ = 0;
  bool mm_out_supported_ = true;
  at::Tensor flat_kv_weight_t_, k_norm_weights_, eps_values_;
  at::Tensor proj_workspace_, k_workspace_, v_workspace_;
};
}  // namespace qvac_grid
