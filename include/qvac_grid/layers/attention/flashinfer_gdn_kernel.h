#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>
#include <map>
#include <string>

namespace qvac_grid {
struct GatedDeltaBatch;
// FlashInfer's decode and batched MTP wrappers, compiled in the sidecar. State is K-last.
class FlashInferGDNKernel {
 public:
  explicit FlashInferGDNKernel(const PackageKernels& kernels) : kernels_(kernels) {}
  [[nodiscard]] at::Tensor decode(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const at::Tensor& indices, bool state_pool) const;
  [[nodiscard]] at::Tensor target_verify(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const at::Tensor& indices, const at::Tensor& intermediate,
      bool disable_state_update = true) const;
  // Backend-shaped entry point: packed tokens, pool-owned speculative rows,
  // and graph buckets that can exceed the intermediate pool's row count.
  [[nodiscard]] at::Tensor target_verify(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& a, const at::Tensor& b, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const at::Tensor& intermediate, const GatedDeltaBatch& batch,
      bool stable_rows = false) const;
 private:
  struct Module {
    TVMFFISafeCallType function = nullptr;
    at::Tensor cu_seqlens;
    at::Tensor scatter_indices;
  };
  const PackageKernels& kernels_;
  mutable std::map<std::string, Module> modules_;
  mutable std::map<std::string, at::Tensor> verify_buffers_;
};
}  // namespace qvac_grid
