#pragma once

#include "qvac_grid/kernels/aot_kernel_package.h"

#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {

struct FlashMlaSparseDecodeResult {
  at::Tensor output;
  at::Tensor logsumexp;
  at::Tensor scheduler_metadata;
  at::Tensor num_splits;
};

// Native C10 dispatcher bindings for the FlashMLA kernels DeepSeek V4 is served
// with on SM90: sgl-flash-mla 1.0.0's `flash_mla_legacy` operators
// (`_C_legacy`). The shared object contains SASS only and has no Python
// initializer; serving only boxes the unchanged operator schemas.
class FlashMlaAot final {
 public:
  FlashMlaAot(const AotKernelPackage& package, int device_index);

  [[nodiscard]] std::vector<at::Tensor> decoding_metadata(
      const at::Tensor& sequence_lengths, std::int64_t query_tokens_per_head,
      std::int64_t kv_heads, std::optional<std::int64_t> query_heads,
      bool fp8_kv_cache, std::optional<std::int64_t> topk) const;

  // flash_mla_sparse_fwd(use_legacy=True): (output, max_logits, lse). The
  // default asks for base-2 statistics (return_log2_lse=True); flash_mla's own
  // default (None) gives natural-log ones.
  [[nodiscard]] std::vector<at::Tensor> sparse_prefill(
      const at::Tensor& query, const at::Tensor& kv,
      const at::Tensor& indices, double softmax_scale,
      std::int64_t value_head_dimension, const at::Tensor& attention_sink,
      const at::Tensor& topk_length, bool log2_statistics = true) const;

  // The FlashMLA scheduler-object ABI used by DSV4 decode. Optional scheduler
  // tensors may be undefined on the first call; the returned tensors are
  // retained by the caller and fed back on later steps.
  [[nodiscard]] FlashMlaSparseDecodeResult sparse_decode(
      const at::Tensor& query, const at::Tensor& kv_cache,
      const at::Tensor& indices, const at::Tensor& topk_length,
      const at::Tensor& attention_sink,
      const at::Tensor& scheduler_metadata, const at::Tensor& num_splits,
      const at::Tensor& extra_kv_cache, const at::Tensor& extra_indices,
      const at::Tensor& extra_topk_length,
      std::int64_t value_head_dimension, double softmax_scale) const;
  // fused_norm_rope_attn_rope_cast_fwd (SM100 MegaAttention prefill): Q RoPE,
  // sparse attention, inverse output RoPE and the per-32 FP8 cast in one
  // kernel. query is unroped in the Q-chunk-interleaved layout; returns
  // (out_fp8 [T, wv_groups, 8 * d_v], out_sf int32 MN-major packed UE8M0
  // [T, wv_groups, 8 * d_v / 128], max_logits, lse).
  [[nodiscard]] std::vector<at::Tensor> mega_prefill(
      const at::Tensor& query, const at::Tensor& kv, const at::Tensor& indices,
      double softmax_scale, std::int64_t value_head_dimension,
      const at::Tensor& attention_sink, const at::Tensor& topk_length,
      const at::Tensor& positions, const at::Tensor& cos_sin_cache,
      std::int64_t rope_dim, std::int64_t wv_groups) const;
  [[nodiscard]] bool has_mega_prefill() const noexcept { return mega_prefill_.has_value(); }

 private:
  std::unique_ptr<AotLibrary> library_;
  int device_index_{};
  c10::OperatorHandle metadata_;
  c10::OperatorHandle sparse_prefill_;
  c10::OperatorHandle sparse_decode_;
  std::optional<c10::OperatorHandle> mega_prefill_;
};

}  // namespace qvac_grid
