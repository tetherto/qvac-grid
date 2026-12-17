#pragma once

#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// RMSNorm on CUDA, ordinary BF16 (no residual fusion).
// Both row layouts are compiled before capture. The last dimension is dense;
// slices of fused projection rows may have a larger leading stride.
class RMSNorm final {
 public:
  RMSNorm(ModelWeights&, const std::string& weight_name, std::int64_t hidden,
      double eps, const PackageKernels&, const at::Device&, bool with_residual = false,
      bool deterministic = false);
  at::Tensor forward(const at::Tensor&) const;
  // Update both outputs, normalizing the FP32 sum before the residual cast.
  void forward_residual(at::Tensor& hidden, at::Tensor& residual) const;
 private:
  at::Tensor weight_;
  double eps_;
  const PackageKernels* deterministic_kernels_ = nullptr;
  bool with_residual_;
  TVMFFISafeCallType contiguous_ = nullptr, strided_ = nullptr;
  TVMFFISafeCallType residual_ = nullptr;
};
// RMSNorm for a norm weight held by another module (fused boundaries reading a
// layer's norm parameter): the same FlashInfer CuTe DSL kernels as RMSNorm,
// compiled on first use per width and row layout, which must precede CUDA
// graph capture.
[[nodiscard]] at::Tensor rms_norm(const PackageKernels&, const at::Tensor& x,
    const at::Tensor& weight, double eps);
}  // namespace qvac_grid
