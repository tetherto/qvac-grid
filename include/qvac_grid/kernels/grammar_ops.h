#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {

class PackageKernels;

// The token bitmask: unrestricted rows initially, pinned on CUDA hosts, then
// one nonblocking batch copy.
[[nodiscard]] at::Tensor allocate_token_bitmask(
    std::int64_t vocab_size, std::int64_t batch_size, const at::Device& device);

// The Triton apply_token_bitmask_inplace_kernel, resolved through
// kernels/specs/python_kernel_modules.json and the compile sidecar.
void apply_token_bitmask_inplace(at::Tensor& logits, const at::Tensor& bitmask,
                                const PackageKernels& kernels);

}  // namespace qvac_grid
