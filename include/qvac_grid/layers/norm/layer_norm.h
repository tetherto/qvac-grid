#pragma once

#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// LayerNorm's CUDA BF16-input/FP32-affine path. FlashInfer selects CuTe DSL
// on supported CUDA devices; compile in the sidecar.
class LayerNorm final {
 public:
  LayerNorm(ModelWeights&, const std::string& prefix, std::int64_t hidden_size,
      double eps, const PackageKernels&, const at::Device&);
  at::Tensor forward(const at::Tensor&) const;
 private:
  at::Tensor weight_, bias_;
  double eps_;
  TVMFFISafeCallType function_ = nullptr;
};
}  // namespace qvac_grid
