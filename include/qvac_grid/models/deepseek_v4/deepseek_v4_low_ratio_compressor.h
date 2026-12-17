#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>
namespace qvac_grid {
// Low-ratio compressor, as dsv41_sparse.DeepseekV41Compressor.
// Request-scoped pending-pair state belongs to the attention backend/pool.
// With `fused_gate`, ratio 2 uses one [2D,K] `wkv_gate` projection; it is set
// when the fused c2 kernel is packaged.
class DeepseekV41Compressor {
 public:
  DeepseekV41Compressor(const PackageKernels& kernels, at::Tensor wkv,
      at::Tensor wgate, at::Tensor norm, std::int64_t ratio, double eps,
      bool fused_gate = false);
  [[nodiscard]] std::pair<at::Tensor,at::Tensor> project(const at::Tensor& x) const;
  [[nodiscard]] at::Tensor project_fused(const at::Tensor& x) const;
  [[nodiscard]] const at::Tensor& norm_weight() const { return norm_; }
  [[nodiscard]] double epsilon() const { return eps_; }
  [[nodiscard]] std::int64_t head_dim() const { return wkv_.size(0); }
  [[nodiscard]] at::Tensor finish(const at::Tensor& kv) const;
  [[nodiscard]] static at::Tensor pool_pairs(const at::Tensor& kv, const at::Tensor& scores);
 private:
  const PackageKernels* kernels_;
  at::Tensor wkv_, wgate_, norm_, wkv_gate_;
  std::int64_t ratio_;
  double eps_;
};
}  // namespace qvac_grid
