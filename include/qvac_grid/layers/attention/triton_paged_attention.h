#pragma once

#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {

// Triton page-size-one MHA/GQA backend. Geometry
// comes from the package; split scheduling queries the device at run time.
class TritonPagedAttention final {
 public:
  TritonPagedAttention(const PackageKernels& kernels, std::int64_t heads,
                       std::int64_t kv_heads, std::int64_t head_dim);
  void plan(const at::Tensor& qo_host, const at::Tensor& kv_host, bool decode);
  void copy_plan_to(TritonPagedAttention& rank) const;
  void run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
           const at::Tensor& k_cache, const at::Tensor& v_cache,
           const at::Tensor& qo, const at::Tensor& kv,
           const at::Tensor& indices, at::Tensor& out, double scale,
           double k_scale, double v_scale) const;

 private:
  const PackageKernels& kernels_;
  at::Device device_;
  std::int64_t heads_, kv_heads_, dim_, block_m_, block_n_, warps_, max_splits_;
  std::int64_t batch_ = 0, max_extend_ = 0;
  bool decode_ = false;
  at::Tensor qo_host_, kv_host_, splits_, uneven_batch_, partial_, lse_, prefix_indptr_,
      prefix_take_;
};

}  // namespace qvac_grid
