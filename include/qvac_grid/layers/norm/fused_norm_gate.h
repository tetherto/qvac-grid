#pragma once

#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <string>

namespace qvac_grid {
// layer_norm_gated_fwd's rows per program for D <= 512: 32, or 8 on SM 10.3
// with PDL for BF16 D=128 when 8 <= rows <= 256 (RMSNorm, sigmoid gate) or
// rows == 64 (other modes).
[[nodiscard]] std::int64_t layer_norm_gated_block_rows(std::int64_t rows, std::int64_t hidden,
    at::ScalarType dtype, bool rms_sigmoid, bool pdl, int cc_major, int cc_minor);

// FusedRMSNormGated: RMSNorm of each D-wide row of x times activation(g), the
// Triton layer_norm_gated_fwd_kernel compiled at run time. Rows-per-program
// BT, PDL and the strided-gate path follow layer_norm_gated_fwd; the output
// overwrites x. D > 512 (which needs a per-row kernel) is rejected.
class FusedRMSNormGated final {
 public:
  FusedRMSNormGated(ModelWeights&, const std::string& weight_name, std::int64_t hidden,
      double eps, std::string activation, const PackageKernels&, const at::Device&,
      at::ScalarType dtype);
  // x: [..., D]; g: x's shape, or [T, H, D] with a dense last dimension and
  // heads D apart (a column slice of a fused projection), passed by strides.
  at::Tensor forward(const at::Tensor& x, const at::Tensor& g) const;
  const at::Tensor& weight() const noexcept { return weight_; }

 private:
  const PackageKernels& kernels_;
  at::Tensor weight_;
  std::int64_t hidden_;
  double eps_;
  std::string activation_;
  bool pdl_;
  int cc_major_ = 0, cc_minor_ = 0;
};
}  // namespace qvac_grid
