#pragma once
#include <ATen/ATen.h>
namespace qvac_grid {
class PackageKernels;
struct GatedDeltaConfig;
struct GatedDeltaBatch;
// The indexed causal-convolution boundary of the GDN attention backend.
// Parameters belong to the shared layer; state and metadata belong to pools/backend.
struct GDNConvolutionOutput {
  at::Tensor mixed_qkv, z, b, a;
};
[[nodiscard]] GDNConvolutionOutput gdn_convolution_decode(
    const PackageKernels& kernels, const GatedDeltaConfig& config,
    const at::Tensor& weight, const at::Tensor& conv_states,
    const at::Tensor& qkvz, const at::Tensor& ba, const GatedDeltaBatch& batch);
void gdn_convolution_extend(const PackageKernels& kernels,
    const at::Tensor& weight, const at::Tensor& conv_states,
    const at::Tensor& x, const at::Tensor& conv_out, const GatedDeltaBatch& batch);
[[nodiscard]] at::Tensor gdn_convolution_verify(const PackageKernels& kernels,
    const at::Tensor& weight, const at::Tensor& conv_states,
    const at::Tensor& windows, const at::Tensor& mixed_qkv,
    const GatedDeltaBatch& batch, bool pdl);
}  // namespace qvac_grid
