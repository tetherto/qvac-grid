#pragma once
#include <ATen/ATen.h>
#include <utility>

namespace qvac_grid {
class PackageKernels;
// NVFP4 Marlin transformations, shared by linears and MoE.
at::Tensor nvfp4_marlin_process_scales(const at::Tensor& scales);
at::Tensor nvfp4_marlin_process_global_scale(const at::Tensor& global_scale);
std::pair<std::int64_t, std::int64_t> nvfp4_marlin_padded_nk(std::int64_t n, std::int64_t k);
struct Nvfp4MarlinWeights {
  at::Tensor weight, scales, global_scale, workspace;
};
// prepare_nvfp4_layer_for_marlin. Serialized checkpoint layout in, repacked
// W4A16 layout out; the caller retains logical dimensions and activation dtype.
Nvfp4MarlinWeights prepare_nvfp4_marlin(const at::Tensor& weight,
    const at::Tensor& scales, const at::Tensor& global_scale,
    at::ScalarType activation_dtype, std::int64_t group_size,
    const PackageKernels& kernels);
at::Tensor apply_nvfp4_marlin(const at::Tensor& input, const Nvfp4MarlinWeights& weights,
    int64_t size_n, int64_t size_k, const std::optional<at::Tensor>& bias,
    const PackageKernels& kernels);
}  // namespace qvac_grid
