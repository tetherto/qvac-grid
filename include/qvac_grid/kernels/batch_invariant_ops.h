#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <utility>

namespace qvac_grid {

class PackageKernels;

namespace batch_invariant {

// aten::linear(input, weight, bias). With --enable-deterministic-inference the
// matrix product is batch invariant: aligned BF16 products with a contiguous
// [N,K] weight use DeepGEMM; other layouts use the persistent Triton matmul.
// Outside deterministic mode this calls ATen.
[[nodiscard]] at::Tensor linear(const at::Tensor& input, const at::Tensor& weight,
                                const PackageKernels* kernels,
                                const std::optional<at::Tensor>& bias = std::nullopt);
[[nodiscard]] at::Tensor mm(const at::Tensor& a, const at::Tensor& b,
                            const PackageKernels* kernels);

// Batch-invariant replacements for the matching aten ops. Outside deterministic
// mode these call ATen. The single-dimension mean intentionally keeps input
// dtype even when dtype=float32 is requested; multi-dimension mean accumulates
// in fp32.
[[nodiscard]] at::Tensor log_softmax(const at::Tensor& input, std::int64_t dim,
                                    const PackageKernels* kernels);
[[nodiscard]] at::Tensor mean(const at::Tensor& input, at::IntArrayRef dims,
                              bool keepdim, const PackageKernels* kernels,
                              std::optional<at::ScalarType> dtype = std::nullopt);
[[nodiscard]] at::Tensor rms_norm(const at::Tensor& input,
                                  at::IntArrayRef normalized_shape,
                                  const std::optional<at::Tensor>& weight,
                                  std::optional<double> eps,
                                  const PackageKernels* kernels);
[[nodiscard]] std::pair<at::Tensor, at::Tensor> fused_add_rms_norm(
    const at::Tensor& input, const at::Tensor& residual, const at::Tensor& weight,
    double eps, const PackageKernels& kernels);
void prepare_rms_norm(const PackageKernels& kernels, at::ScalarType dtype,
                      std::int64_t width, double eps, bool with_residual);

}  // namespace batch_invariant
}  // namespace qvac_grid
