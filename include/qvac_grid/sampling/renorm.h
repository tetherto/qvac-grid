#pragma once
#include "qvac_grid/kernels/package_kernels.h"
namespace qvac_grid {
// Every TP rank must compute the same distribution.
inline bool sampling_renorm_deterministic(std::int64_t tp_size, bool deterministic) {
  return deterministic || tp_size > 1;
}
at::Tensor sampling_top_k_renorm(const PackageKernels&, const at::Tensor& probs,
                               const at::Tensor& top_ks, bool deterministic);
at::Tensor sampling_top_p_renorm(const PackageKernels&, const at::Tensor& probs,
                               const at::Tensor& top_ps, bool deterministic);
}  // namespace qvac_grid
