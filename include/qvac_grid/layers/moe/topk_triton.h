#pragma once
#include "qvac_grid/layers/moe/topk.h"

namespace qvac_grid {
class PackageKernels;
TopKKernel make_topk_kernel(const TopKConfig&, PackageKernels&, const at::Device&);
// Shared sqrtsoftplus routing, including token-specific correction for verify.
// Selects the package's CUDA warp exports, or the Triton path for
// configurations outside that router's coverage.
std::pair<at::Tensor, at::Tensor> sqrtsoftplus_topk(
    const PackageKernels& kernels, const at::Tensor& logits,
    const at::Tensor& correction_bias, std::int64_t topk,
    double routed_scaling_factor, bool sqrtsoftplus_log1p,
    const at::Tensor& correction_bias_alt = {}, const at::Tensor& input_ids = {},
    std::optional<std::int64_t> bias_alt_token_id = {}, double renormalize_epsilon = 0.0,
    bool apply_routed_scaling_factor_on_output = true);
// The existing moe_fused_gate softmax specialization. Other scoring
// paths fail explicitly until their device adapters are installed.
TopKKernel make_triton_topk_kernel(const TopKConfig& config,
                                  PackageKernels& kernels,
                                  const at::Device& device);
}  // namespace qvac_grid
