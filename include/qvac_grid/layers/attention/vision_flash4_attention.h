#pragma once

#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>
#include <array>

namespace qvac_grid {

// Vision attention through the FA4 varlen kernel on SM10x. One instance
// serves one encoder geometry (dtype, local Q/KV heads, head dims). On SM10x
// the _flash_attn_fwd compile key depends on the call only through q_stage
// (packed max_seqlen above tile_m), so both q_stage modules are compiled
// through the shared sidecar at construction, before graph capture, and every
// image size reuses them. No model/TP defaults.
class VisionFlash4Attention final {
 public:
  VisionFlash4Attention(const PackageKernels&, at::ScalarType dtype,
      std::int64_t query_heads, std::int64_t kv_heads, std::int64_t head_dim,
      std::int64_t head_dim_v);

  // q/k/v: [tokens, heads, dim]; cu_seqlens: int32 [sequences + 1] covering
  // every token; max_seqlen: the longest sequence (host value).
  [[nodiscard]] at::Tensor forward(const at::Tensor& query,
      const at::Tensor& key, const at::Tensor& value,
      const at::Tensor& cu_seqlens, std::int64_t max_seqlen,
      double softmax_scale) const;

  // interface._flash_attn_fwd on SM10x without an architecture forward host:
  // 128 x 128 tiles, q_stage 2 when the packed query rows exceed tile_m.
  static constexpr std::int64_t tile_m = 128;
  [[nodiscard]] static int q_stage(std::int64_t max_seqlen,
                                   std::int64_t qhead_per_kvhead) noexcept {
    return max_seqlen * qhead_per_kvhead > tile_m ? 2 : 1;
  }

 private:
  int device_;
  at::ScalarType dtype_;
  std::int64_t heads_, kv_heads_, head_dim_, head_dim_v_;
  std::array<TVMFFISafeCallType, 2> functions_{};  // q_stage 1, 2
};

}  // namespace qvac_grid
