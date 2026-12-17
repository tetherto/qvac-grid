#pragma once
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// FlashInfer's trtllm_ragged_attention_deepseek with ordinary causal MHA
// settings. Shares its backend's workspace with sparse MLA.
class TrtllmRaggedAttention final {
 public:
  TrtllmRaggedAttention(const PackageKernels&, at::Tensor workspace);
  at::Tensor forward(const at::Tensor& query, const at::Tensor& key,
      const at::Tensor& value, const at::Tensor& seq_lens,
      const at::Tensor& cu_query, const at::Tensor& cu_key,
      std::int64_t max_query, std::int64_t max_key, double scale) const;
 private:
  TVMFFISafeCallType function_;
  at::Tensor workspace_;
  int sms_ = 0;
};
}  // namespace qvac_grid
