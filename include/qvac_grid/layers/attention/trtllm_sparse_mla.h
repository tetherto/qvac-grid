#pragma once
#include <ATen/ATen.h>
#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {
// The TRT-LLM single-pool sparse MLA call. Inputs already carry the model's
// query/KV quantization and physical token IDs. The query and cache rows are
// kv_lora_rank + qk_rope_head_dim wide; only the NoPE layout
// (qk_rope_head_dim == 0) passes per-row sparse lengths.
class TrtllmSparseMla final {
 public:
  // `workspace`, when defined, is a shared byte buffer of at least
  // workspace_bytes on the package device; otherwise one is allocated.
  TrtllmSparseMla(const PackageKernels&, std::int64_t workspace_bytes,
      std::int64_t max_queries, std::int64_t local_heads, at::Tensor workspace = {},
      std::int64_t qk_rope_head_dim = 0);
  at::Tensor forward(const at::Tensor& query, const at::Tensor& paged_cache,
      const at::Tensor& physical_topk, const at::Tensor& seq_lens,
      std::int64_t max_seq_len, double scale) const;
  const at::Tensor& workspace() const { return workspace_; }
 private:
  const PackageKernels& kernels_;
  TVMFFISafeCallType function_;
  at::Tensor workspace_, counters_;
  std::int64_t max_queries_, heads_, rope_;
  int sms_ = 0;
  bool pdl_;
};
}  // namespace qvac_grid
