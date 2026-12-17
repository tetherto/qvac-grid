#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {
class PackageKernels;

// Mutates Q/K in a fused QKV projection; V remains untouched. The caller owns
// the rotary table.
void table_qk_norm_rope_(const PackageKernels& kernels, at::Tensor qkv,
    const at::Tensor& positions, const at::Tensor& q_weight,
    const at::Tensor& k_weight, const at::Tensor& cos_sin_cache,
    std::int64_t num_q_heads, std::int64_t num_k_heads, std::int64_t head_dim,
    double eps, bool match_cuda = false, const at::Tensor& axis_map = {});
}  // namespace qvac_grid
