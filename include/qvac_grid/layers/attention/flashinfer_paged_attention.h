#pragma once

#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/forward_mode.h"

#include <ATen/ATen.h>
#include <tvm/ffi/any.h>

#include <cstdint>
#include <string>
#include <string_view>

namespace qvac_grid {

// FlashInfer BatchPrefillWithPagedKVCacheWrapper (backend "fa2", NHD) over a
// packaged batch_prefill module, as FlashInferAttnBackend drives it: one
// plan() per forward shared by every attention layer, then one paged_run() per
// layer. Decode uses the same module (use_tensor_cores).
class FlashInferPagedAttention final {
 public:
  // swa_module: the use_sliding_window variant of `module`, planned when
  // window_left >= 0; empty when the package does not ship it.
  FlashInferPagedAttention(const PackageKernels& kernels, std::string module,
                           const at::Device& device, std::int64_t num_qo_heads,
                           std::int64_t num_kv_heads, std::int64_t head_dim,
                           std::int64_t page_size, bool cuda_graph,
                           std::string swa_module = {});

  [[nodiscard]] bool cuda_graph() const noexcept { return cuda_graph_; }
  // window_left of the last plan(): -1 unless the SWA module is planned.
  [[nodiscard]] std::int64_t window_left() const noexcept { return plan_window_left_; }

  // plan(): host int32 indptrs [batch + 1] and last-page lengths [batch].
  // plan() always passes causal false; run() chooses the masking.
  // window_left >= 0 plans the SWA module.
  void plan(const at::Tensor& qo_indptr_host, const at::Tensor& kv_indptr_host,
            const at::Tensor& kv_last_page_len_host, std::int64_t total_num_rows,
            ForwardMode mode = ForwardMode::EXTEND, std::int64_t uniform_q_len = 0,
            std::int64_t window_left = -1);

  // Custom mask of the following run() calls (MaskMode.CUSTOM): the packed
  // uint8 mask (segment_packbits, bitorder little) and its byte indptr
  // [batch + 1], both device tensors that stay alive until cleared.
  // Undefined tensors clear it (causal / non-causal by run()'s flag).
  void set_custom_mask(const at::Tensor& packed_mask, const at::Tensor& mask_indptr);
  // Re-plan the same ForwardBatch on another local rank, using cached host
  // metadata rather than reading the leader's device arrays back.
  void copy_plan_to(FlashInferPagedAttention& rank) const;

  // paged_run(): q [T, Hq, D] bf16, caches [slots, page, Hkv, D], device
  // indptrs/indices; writes out [T, Hq, D]. window_left >= 0 requires a
  // window plan (the planned module masks the window).
  void run(const at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
           const at::Tensor& qo_indptr, const at::Tensor& kv_indptr,
           const at::Tensor& kv_indices, const at::Tensor& kv_last_page_len,
           at::Tensor& out, bool causal, double sm_scale,
           const at::Tensor& lse = {}, std::int64_t window_left = -1) const;

 private:
  [[nodiscard]] const std::string& planned_module() const noexcept {
    return plan_window_left_ >= 0 ? swa_module_ : module_;
  }
  const PackageKernels& kernels_;
  std::string module_, swa_module_;
  at::Device device_;
  std::int64_t num_qo_heads_, num_kv_heads_, head_dim_, page_size_;
  bool cuda_graph_;
  at::Tensor float_workspace_;
  at::Tensor int_workspace_;
  at::Tensor alibi_slopes_;
  at::Tensor custom_mask_, mask_indptr_;
  tvm::ffi::Any plan_info_;
  at::Tensor plan_qo_, plan_kv_, plan_last_;
  std::int64_t plan_rows_ = 0;
  std::int64_t plan_uniform_q_len_ = 0;
  std::int64_t plan_window_left_ = -1;
  ForwardMode plan_mode_ = ForwardMode::EXTEND;
};

// FlashInfer BatchPrefillWithRaggedKVCacheWrapper (NHD, backend "auto") as
// FlashInferAttnBackend drives it for text prefill: one plan() per
// forward with the query indptr as both indptrs (no causal flag, no window),
// then one causal run() per layer over the fresh K/V. "auto" resolves through
// flashinfer_determine_attention_backend (no custom mask, Q and K/V of
// `dtype`); the package must ship the resolved backend's module, otherwise
// construction fails naming it.
class FlashInferRaggedAttention final {
 public:
  FlashInferRaggedAttention(const PackageKernels& kernels, const at::Device& device,
                            std::int64_t num_qo_heads, std::int64_t num_kv_heads,
                            std::int64_t head_dim, at::ScalarType dtype);

  // "fa2" or "fa3", and the package operation of its module.
  [[nodiscard]] const std::string& backend() const noexcept { return backend_; }
  [[nodiscard]] const std::string& module() const noexcept { return module_; }

  // plan(qo_indptr, qo_indptr, ...): host int32 query indptr [batch + 1].
  void plan(const at::Tensor& qo_indptr_host);
  // forward(q, k, v, causal=True, sm_scale=, window_left=-1): q [T, Hq, D],
  // k/v [T, Hkv, D], device indptr; writes out [T, Hq, D] and, when given,
  // the LSE [T, Hq] (forward_return_lse).
  void run(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
           const at::Tensor& qo_indptr, at::Tensor& out, double sm_scale,
           const at::Tensor& lse = {}) const;

 private:
  const PackageKernels& kernels_;
  at::Device device_;
  std::int64_t num_qo_heads_, num_kv_heads_, head_dim_;
  std::string backend_, module_;
  // Allocated by the first plan(), as the wrapper's buffers are first used.
  at::Tensor float_workspace_, int_workspace_, alibi_slopes_;
  tvm::ffi::Any plan_info_;
};

// FlashInfer's determine_attention_backend for wrappers built with
// backend "auto" (no positional encoding, no FP16 QK reduction): "fa3" on SM90
// with a CUDA >= 12.3 build when is_fa3_backend_supported and
// is_fa3_prefill_head_dim_supported accept the call, otherwise "fa2".
[[nodiscard]] std::string flashinfer_determine_attention_backend(
    const CudaBackendDomain& device, bool use_custom_mask, at::ScalarType q_dtype,
    at::ScalarType kv_dtype, std::int64_t head_dim_qk, std::int64_t head_dim_vo);

// Semantic package operation of a FlashInfer batch prefill module (BF16
// query): batch_prefill_bf16_<kv>_hd<D>[_swa], with "_fa3" appended for the
// fa3 backend's module (get_batch_prefill_uri appends "_sm90" to its URI).
[[nodiscard]] std::string flashinfer_batch_prefill_module(at::ScalarType kv_dtype,
    std::int64_t head_dim, bool sliding_window, std::string_view backend = "fa2");

// Per-request mask offsets, then segment_packbits(custom_mask, mask_indptr,
// bitorder="little") as plan() does with a custom mask: bool mask [sum of
// qo_len * kv_len per request] on the device, host int32 qo/kv indptrs
// (page size 1). Returns the packed uint8 mask and its device byte indptr.
struct PackedAttentionMask {
  at::Tensor packed;
  at::Tensor indptr;
};
[[nodiscard]] PackedAttentionMask flashinfer_pack_custom_mask(const PackageKernels& kernels,
                                                              const at::Tensor& mask,
                                                              const at::Tensor& qo_indptr_host,
                                                              const at::Tensor& kv_indptr_host);

// FlashInfer's get_alibi_slopes(n): passed to paged_run even without ALiBi
// position encoding.
[[nodiscard]] at::Tensor flashinfer_alibi_slopes(std::int64_t num_heads,
                                                 const at::Device& device);

}  // namespace qvac_grid
