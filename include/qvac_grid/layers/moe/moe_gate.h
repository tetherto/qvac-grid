#pragma once
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/tiny_gemm.h"
namespace qvac_grid {
// MoEGate: BF16 tiny-GEMM/cuBLAS FP32 logits, or FP32 linear.
class MoEGate {
 public:
  MoEGate(ModelWeights&, const std::string& prefix, int64_t hidden, int64_t experts,
      at::ScalarType weight_dtype, const at::Device&, const PackageKernels&);
  at::Tensor forward(const at::Tensor&) const;
  at::Tensor weight, e_score_correction_bias;
 private:
  TVMFFISafeCallType tiny_ = nullptr;
  std::unique_ptr<TinyGemm> target_tiny_;
};
} // namespace qvac_grid
