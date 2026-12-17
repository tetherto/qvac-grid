#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <optional>

namespace qvac_grid {
// Package-selected conv/recurrence/output-norm fusion. Prepared buffers retain
// their addresses across weight reloads.
class KDAFusedDecode final {
 public:
  KDAFusedDecode(const PackageKernels&, std::int64_t heads, std::int64_t dim,
      std::int64_t conv_width, std::optional<double> lower_bound);
  void prepare(const at::Tensor& conv_weight, const at::Tensor& a_log,
      const at::Tensor& norm_weight);
  bool covered(const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b,
      const at::Tensor& conv_state, const at::Tensor& state,
      const at::Tensor& indices, const at::Tensor& norm_gate) const;
  at::Tensor forward(const at::Tensor& qkv, const at::Tensor& a, const at::Tensor& b,
      const at::Tensor& conv_state, const at::Tensor& state,
      const at::Tensor& indices, const at::Tensor& norm_gate,
      const at::Tensor& dt_bias, double eps) const;
 private:
  TVMFFISafeCallType run_ = nullptr;
  std::int64_t heads_, dim_, max_blocks_ = 0;
  std::optional<double> lower_bound_;
  at::Tensor wq_, wk_, wv_, bias_, a_log_, norm_;
};
}  // namespace qvac_grid
