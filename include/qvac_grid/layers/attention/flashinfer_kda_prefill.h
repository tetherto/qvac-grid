#pragma once
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/ATen.h>

namespace qvac_grid {
// FlashInfer kda_prefill_cute / kda_chunked_bt16.
// The exported host_unified owns SM10x engine/decomposition dispatch.
class FlashInferKDAPrefill final {
 public:
  struct Checkpoints {
    at::Tensor track_state, track_rows, cu_starts, indices;
    std::int64_t every_n_tokens = 0;
    bool direct_output = false;
  };
  FlashInferKDAPrefill(const PackageKernels& kernels, double lower_bound);
  [[nodiscard]] at::Tensor forward(
      const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const at::Tensor& gate, const at::Tensor& beta, const at::Tensor& a_log,
      const at::Tensor& dt_bias, const at::Tensor& state,
      const at::Tensor& state_indices, const at::Tensor& cu_seqlens,
      const Checkpoints* checkpoints = nullptr) const;
 private:
  at::Device device_;
  int sms_{};
  std::int64_t tile_{}, dim_{}, qk_elements_{}, diag_elements_{}, chunks_per_cta_{};
  TVMFFISafeCallType plain_{}, checkpoints_{};
};
}  // namespace qvac_grid
