#pragma once
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// BF16-weight tiny_gemm: packaged schedules, selected with the actual device SM
// count and a cluster-occupancy probe before graph capture.
class TinyGemm {
 public:
  TinyGemm(const PackageKernels&, int64_t n, int64_t k, at::ScalarType output_dtype);
  at::Tensor forward(const at::Tensor& x, const at::Tensor& weight) const;
  // forward into `output` [M, N] (contiguous, the output dtype).
  void forward_into(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& output) const;
  int64_t mma_min_m() const { return mma_min_m_; }
  // Rows the package qualifies this shape for (selector consumer_max_m, 16
  // without one); callers take their large-batch path above it.
  int64_t max_rows() const { return max_rows_; }
  const std::string& simt_schedule() const { return simt_name_; }
  const std::string& mma_schedule() const { return mma_name_; }
 private:
  int device_;
  int64_t n_, k_, mma_min_m_ = int64_t{1} << 30, max_rows_ = 16;
  at::ScalarType output_dtype_;
  TVMFFISafeCallType simt_ = nullptr, mma_ = nullptr;
  std::string simt_name_, mma_name_;
};
}  // namespace qvac_grid
