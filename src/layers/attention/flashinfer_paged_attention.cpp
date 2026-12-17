#include "qvac_grid/layers/attention/flashinfer_paged_attention.h"

#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/model_executor/runtime_options.h"

#include <ATen/core/CachingHostAllocator.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <tvm/ffi/optional.h>

namespace qvac_grid {
namespace {

// One float workspace shared by every wrapper of the backend.
constexpr std::int64_t kFloatWorkspaceBytes = 384LL * 1024 * 1024;
// FlashInfer wrappers: 8 MiB int workspace and its pinned host mirror.
constexpr std::int64_t kIntWorkspaceBytes = 8LL * 1024 * 1024;

at::Tensor shared_float_workspace(const at::Device& device) {
  static std::mutex mutex;
  static std::map<int, at::Tensor> buffers;
  std::lock_guard lock(mutex);
  auto& buffer = buffers[device.index()];
  if (!buffer.defined())
    buffer = at::empty({deterministic_inference() ? 2048LL * 1024 * 1024 : kFloatWorkspaceBytes},
                       at::TensorOptions().device(device).dtype(at::kByte));
  return buffer;
}

// get_alibi_slopes is a constant of the head count; every wrapper of a
// device shares it, so per-step plans issue no host-to-device copy.
at::Tensor shared_alibi_slopes(std::int64_t num_heads, const at::Device& device) {
  static std::mutex mutex;
  static std::map<std::pair<int, std::int64_t>, at::Tensor> slopes;
  std::lock_guard lock(mutex);
  auto& tensor = slopes[{device.index(), num_heads}];
  if (!tensor.defined()) tensor = flashinfer_alibi_slopes(num_heads, device);
  return tensor;
}

// The plan's pinned int workspace: FlashInfer writes its schedule on the CPU,
// then issues a raw async H2D copy. A later overlapped forward may plan the
// same wrapper again before that copy finishes. Own a snapshot per call and
// register its consuming stream, as ATen does for async pinned copies. The
// allocator records completion when the caller's tensor is released,
// including on a failed plan call.
at::Tensor pinned_plan_workspace(const at::Device& device) {
  auto pinned = at::empty({kIntWorkspaceBytes},
                          at::TensorOptions().dtype(at::kByte).pinned_memory(true));
  if (!at::getHostAllocator(at::kCUDA)->record_event(pinned.data_ptr(),
          pinned.storage().data_ptr().get_context(),
          c10::cuda::getCurrentCUDAStream(device.index()).unwrap()))
    throw std::logic_error("FlashInfer plan workspace is not owned by the pinned allocator");
  return pinned;
}

}  // namespace

std::string flashinfer_determine_attention_backend(const CudaBackendDomain& device,
    bool use_custom_mask, at::ScalarType q_dtype, at::ScalarType kv_dtype,
    std::int64_t head_dim_qk, std::int64_t head_dim_vo) {
  // is_fa3_backend_supported: no custom mask; an FP8 KV cache needs an FP8
  // query; no packed NVFP4 (uint8) KV.
  const auto fp8 = [](at::ScalarType t) {
    return t == at::kFloat8_e4m3fn || t == at::kFloat8_e5m2;
  };
  const bool fa3_supported = !use_custom_mask && !(fp8(kv_dtype) && !fp8(q_dtype)) &&
                             kv_dtype != at::kByte;
  // is_fa3_prefill_head_dim_supported.
  const bool head_dims = head_dim_qk == head_dim_vo
      ? (head_dim_qk == 64 || head_dim_qk == 128 || head_dim_qk == 256)
      : head_dim_qk == 192 && head_dim_vo == 128;
  return device.is_sm90a() && fa3_supported && head_dims ? "fa3" : "fa2";
}

std::string flashinfer_batch_prefill_module(at::ScalarType kv_dtype,
    std::int64_t head_dim, bool sliding_window, std::string_view backend) {
  if (head_dim <= 0 || (kv_dtype != at::kBFloat16 && kv_dtype != at::kFloat8_e4m3fn))
    throw std::invalid_argument("FlashInfer batch prefill modules cover BF16/FP8 e4m3 KV with a positive head dim");
  if (backend != "fa2" && backend != "fa3")
    throw std::invalid_argument("FlashInfer batch prefill modules cover the fa2 and fa3 backends, not " +
                                std::string(backend));
  return "batch_prefill_bf16_" + std::string(kv_dtype == at::kBFloat16 ? "bf16" : "e4m3") +
         "_hd" + std::to_string(head_dim) + (sliding_window ? "_swa" : "") +
         (backend == "fa3" ? "_fa3" : "");
}

at::Tensor flashinfer_alibi_slopes(std::int64_t num_heads, const at::Device& device) {
  const std::int64_t n = std::int64_t{1} << static_cast<int>(std::floor(std::log2(num_heads)));
  const double m0 = std::pow(2.0, -8.0 / static_cast<double>(n));
  at::Tensor m = at::pow(m0, at::arange(1, 1 + n, at::TensorOptions().dtype(at::kFloat)));
  if (n < num_heads) {
    const double m_hat = std::pow(2.0, -4.0 / static_cast<double>(n));
    const at::Tensor extra = at::pow(
        m_hat, at::arange(1, 1 + 2 * (num_heads - n), 2, at::TensorOptions().dtype(at::kFloat)));
    m = at::cat({m, extra});
  }
  return m.to(device).to(at::kFloat);
}

FlashInferPagedAttention::FlashInferPagedAttention(
    const PackageKernels& kernels, std::string module, const at::Device& device,
    std::int64_t num_qo_heads, std::int64_t num_kv_heads, std::int64_t head_dim,
    std::int64_t page_size, bool cuda_graph, std::string swa_module)
    : kernels_(kernels),
      module_(std::move(module)),
      swa_module_(std::move(swa_module)),
      device_(device),
      num_qo_heads_(num_qo_heads),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim),
      page_size_(page_size),
      cuda_graph_(cuda_graph),
      float_workspace_(shared_float_workspace(device)),
      int_workspace_(at::empty({kIntWorkspaceBytes},
                               at::TensorOptions().device(device).dtype(at::kByte))),
      alibi_slopes_(shared_alibi_slopes(num_qo_heads, device)) {}

void FlashInferPagedAttention::plan(const at::Tensor& qo_indptr_host,
                                    const at::Tensor& kv_indptr_host,
                                    const at::Tensor& kv_last_page_len_host,
                                    std::int64_t total_num_rows, ForwardMode mode,
                                    std::int64_t uniform_q_len, std::int64_t window_left) {
  if (uniform_q_len < 0)
    throw std::invalid_argument("FlashInfer uniform_q_len must be nonnegative");
  if (window_left >= 0 && swa_module_.empty())
    throw std::invalid_argument("FlashInfer sliding-window attention requires the packaged " +
                                module_ + "_swa module");
  plan_qo_ = qo_indptr_host;
  plan_kv_ = kv_indptr_host;
  plan_last_ = kv_last_page_len_host;
  plan_rows_ = total_num_rows;
  plan_mode_ = mode;
  plan_uniform_q_len_ = uniform_q_len;
  plan_window_left_ = window_left < 0 ? -1 : window_left;
  const std::int64_t batch = qo_indptr_host.size(0) - 1;
  // Per-request KV lengths from the page indptr, last-page lengths and page
  // size, computed on the host arrays.
  const at::Tensor kv_indptr = kv_indptr_host.to(at::kInt).contiguous();
  const at::Tensor last_page_len = kv_last_page_len_host.to(at::kInt).contiguous();
  at::Tensor kv_lens = at::empty({batch}, at::TensorOptions().dtype(at::kInt));
  const auto* indptr = kv_indptr.data_ptr<std::int32_t>();
  const auto* last = last_page_len.data_ptr<std::int32_t>();
  auto* lens = kv_lens.data_ptr<std::int32_t>();
  for (std::int64_t row = 0; row < batch; ++row)
    lens[row] = indptr[row + 1] == indptr[row] ? 0 :
        static_cast<std::int32_t>((indptr[row + 1] - indptr[row] - 1) * page_size_ + last[row]);
  const bool decode = is_decode(mode);
  std::int64_t split = -1;
  // FlashInferAttnBackend: fixed tiles for ordinary eager decode/prefill;
  // captured decode disables splitting. Verify/draft-extend keep defaults.
  if (deterministic_inference() && !(cuda_graph_ && decode) &&
      (decode || mode == ForwardMode::EXTEND)) {
    const char* value = std::getenv(decode ? "SGLANG_FLASHINFER_DECODE_SPLIT_TILE_SIZE"
                                         : "SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE");
    split = value && *value ? std::stoll(value) : (decode ? 2048 : 4096);
  }
  const auto pinned_int_workspace = pinned_plan_workspace(device_);
  plan_info_ = tvm_ffi_call(
      kernels_.tvm_function(planned_module(), "plan"), device_, float_workspace_, int_workspace_,
      pinned_int_workspace, qo_indptr_host, kv_indptr_host, kv_lens, total_num_rows,
      batch, num_qo_heads_, num_kv_heads_, page_size_, cuda_graph_, head_dim_, head_dim_,
      /*causal=*/false, /*window_left=*/plan_window_left_, /*fixed_split_size=*/split,
      /*disable_split_kv=*/deterministic_inference() && cuda_graph_ && decode,
      /*num_colocated_ctas=*/std::int64_t{0},
      uniform_q_len
#if QVAC_GRID_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN
      , /*fixed_uniform_q_len=*/false
#endif
      );
}

void FlashInferPagedAttention::copy_plan_to(FlashInferPagedAttention& rank) const {
  rank.plan(plan_qo_, plan_kv_, plan_last_, plan_rows_, plan_mode_, plan_uniform_q_len_,
            plan_window_left_);
  rank.set_custom_mask(custom_mask_.defined() ? custom_mask_.to(rank.device_) : at::Tensor{},
                       mask_indptr_.defined() ? mask_indptr_.to(rank.device_) : at::Tensor{});
}

void FlashInferPagedAttention::set_custom_mask(const at::Tensor& packed_mask,
                                               const at::Tensor& mask_indptr) {
  custom_mask_ = packed_mask;
  mask_indptr_ = mask_indptr;
}

PackedAttentionMask flashinfer_pack_custom_mask(const PackageKernels& kernels,
                                                const at::Tensor& mask,
                                                const at::Tensor& qo_indptr_host,
                                                const at::Tensor& kv_indptr_host) {
  const at::Tensor qo = qo_indptr_host.to(at::kInt).contiguous();
  const at::Tensor kv = kv_indptr_host.to(at::kInt).contiguous();
  const std::int64_t batch = qo.size(0) - 1;
  // Pinned snapshots let metadata uploads overlap the preceding draft graph.
  const auto host_options = at::TensorOptions().dtype(at::kInt)
      .pinned_memory(mask.is_cuda());
  at::Tensor bits = at::empty({batch + 1}, host_options);
  at::Tensor bytes = at::empty({batch + 1}, host_options);
  const auto* q = qo.data_ptr<std::int32_t>();
  const auto* k = kv.data_ptr<std::int32_t>();
  auto* b = bits.data_ptr<std::int32_t>();
  auto* y = bytes.data_ptr<std::int32_t>();
  b[0] = y[0] = 0;
  for (std::int64_t row = 0; row < batch; ++row) {
    const std::int32_t segment = (q[row + 1] - q[row]) * (k[row + 1] - k[row]);
    b[row + 1] = b[row] + segment;
    y[row + 1] = y[row] + (segment + 7) / 8;
  }
  const auto device = mask.device();
  PackedAttentionMask result;
  result.indptr = bytes.to(device, /*non_blocking=*/true);
  result.packed = at::empty({y[batch]}, mask.options().dtype(at::kByte));
  tvm_ffi_call(kernels.tvm_function("quantization", "segment_packbits"), device,
               mask.contiguous().view(-1), bits.to(device, /*non_blocking=*/true), result.indptr,
               std::string("little"), result.packed);
  return result;
}

void FlashInferPagedAttention::run(const at::Tensor& q, const at::Tensor& k_cache,
                                   const at::Tensor& v_cache, const at::Tensor& qo_indptr,
                                   const at::Tensor& kv_indptr, const at::Tensor& kv_indices,
                                   const at::Tensor& kv_last_page_len, at::Tensor& out,
                                   bool causal, double sm_scale, const at::Tensor& lse,
                                   std::int64_t window_left) const {
  // A layer window reaches the kernel only through a wrapper planned with one
  // (the SWA module).
  if (window_left >= 0 && plan_window_left_ < 0)
    throw std::logic_error("FlashInfer sliding-window run requires a window plan");
  // MaskMode: NON_CAUSAL 0, CAUSAL 1; QKVLayout NHD 0. rope_scale 1.0 and
  // rope_theta 1e4 are the wrapper defaults (unused without RoPE).
  // MaskMode CUSTOM 2 whenever a custom mask is set.
  const tvm::ffi::Optional<tvm::ffi::Tensor> none;
  const auto call = [&](const auto& custom_mask, const auto& mask_indptr, std::int64_t mode) {
    tvm_ffi_call(kernels_.tvm_function(planned_module(), "paged_run"), device_, float_workspace_,
                 int_workspace_, plan_info_, q, k_cache, v_cache, qo_indptr, kv_indptr,
                 kv_indices, kv_last_page_len, out,
                 lse.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(lse)) : none,
                 /*mask_mode=*/mode, /*layout=*/std::int64_t{0},
                 /*window_left=*/window_left < 0 ? std::int64_t{-1} : window_left,
                 /*enable_pdl=*/true, custom_mask,
                 mask_indptr, OwnedTensor{alibi_slopes_}, /*prefix_len*/ none,
                 /*token_pos_in_items*/ none, /*max_item_len*/ none, /*k_cache_sf*/ none,
                 /*v_cache_sf*/ none, /*logits_soft_cap=*/0.0, sm_scale, /*rope_rcp_scale=*/1.0,
                 /*rope_rcp_theta=*/1.0 / 1e4, /*token_pos_in_items_len=*/std::int64_t{0});
  };
  if (custom_mask_.defined())
    call(OwnedTensor{custom_mask_}, OwnedTensor{mask_indptr_}, std::int64_t{2});
  else
    call(none, none, std::int64_t{causal ? 1 : 0});
}

FlashInferRaggedAttention::FlashInferRaggedAttention(const PackageKernels& kernels,
    const at::Device& device, std::int64_t num_qo_heads, std::int64_t num_kv_heads,
    std::int64_t head_dim, at::ScalarType dtype)
    : kernels_(kernels),
      device_(device),
      num_qo_heads_(num_qo_heads),
      num_kv_heads_(num_kv_heads),
      head_dim_(head_dim) {
  if (dtype != at::kBFloat16)
    throw std::invalid_argument("FlashInfer ragged prefill modules cover BF16 Q/K/V");
  const auto* properties = at::cuda::getDeviceProperties(device.index());
  backend_ = flashinfer_determine_attention_backend(
      CudaBackendDomain{properties->major, properties->minor, CUDART_VERSION},
      /*use_custom_mask=*/false, dtype, dtype, head_dim, head_dim);
  module_ = flashinfer_batch_prefill_module(dtype, head_dim, false, backend_);
  if (!kernels.has_module(module_))
    throw std::invalid_argument("FlashInfer ragged prefill on this GPU uses the " + backend_ +
        " backend (determine_attention_backend), but the package has no " + module_ + " module");
}

void FlashInferRaggedAttention::plan(const at::Tensor& qo_indptr_host) {
  if (!float_workspace_.defined()) {
    float_workspace_ = shared_float_workspace(device_);
    int_workspace_ = at::empty({kIntWorkspaceBytes},
                               at::TensorOptions().device(device_).dtype(at::kByte));
    alibi_slopes_ = shared_alibi_slopes(num_qo_heads_, device_);
  }
  // Ragged plan arguments: kv_len_arr is the host kv_indptr's diff;
  // total_num_rows its last query offset.
  const at::Tensor indptr = qo_indptr_host.to(at::kInt).contiguous();
  const std::int64_t batch = indptr.size(0) - 1;
  const at::Tensor kv_lens = (indptr.narrow(0, 1, batch) - indptr.narrow(0, 0, batch)).contiguous();
  const std::int64_t total_num_rows = indptr.const_data_ptr<std::int32_t>()[batch];
  const auto pinned_int_workspace = pinned_plan_workspace(device_);
  // Positional plan arguments: page_size 1, no CUDA graph, causal false and
  // window_left -1, as text prefill plans them.
  if (backend_ == "fa3") {
    plan_info_ = tvm_ffi_call(kernels_.tvm_function(module_, "plan"), device_, float_workspace_,
        int_workspace_, pinned_int_workspace, indptr, indptr, kv_lens, total_num_rows, batch,
        num_qo_heads_, num_kv_heads_, /*page_size=*/std::int64_t{1}, /*enable_cuda_graph=*/false,
        head_dim_, head_dim_, /*causal=*/false, /*window_left=*/std::int64_t{-1});
    return;
  }
  plan_info_ = tvm_ffi_call(kernels_.tvm_function(module_, "plan"), device_, float_workspace_,
      int_workspace_, pinned_int_workspace, indptr, indptr, kv_lens, total_num_rows, batch,
      num_qo_heads_, num_kv_heads_, /*page_size=*/std::int64_t{1}, /*enable_cuda_graph=*/false,
      head_dim_, head_dim_, /*causal=*/false, /*window_left=*/std::int64_t{-1},
      /*fixed_split_size=*/std::int64_t{-1}, /*disable_split_kv=*/false,
      /*num_colocated_ctas=*/std::int64_t{0}, /*uniform_q_len=*/std::int64_t{0}
#if QVAC_GRID_FLASHINFER_PREFILL_FIXED_UNIFORM_Q_LEN
      , /*fixed_uniform_q_len=*/false
#endif
      );
}

void FlashInferRaggedAttention::run(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& qo_indptr, at::Tensor& out,
    double sm_scale, const at::Tensor& lse) const {
  if (!float_workspace_.defined())
    throw std::logic_error("FlashInfer ragged prefill runs before its plan");
  const tvm::ffi::Optional<tvm::ffi::Tensor> none;
  const auto maybe_lse =
      lse.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(lse)) : none;
  // get_batch_prefill_module's ragged_run: MaskMode CAUSAL 1, QKVLayout NHD 0,
  // window_left -1, enable_pdl, then the backend's own trailing arguments.
  if (backend_ == "fa3") {
    // FA3 BF16: prefix_len, token_pos_in_items and max_item_len pointers,
    // scale_v (no tensor, scalar 1.0),
    // logits_soft_cap, sm_scale, scale_v_scalar, token_pos_in_items_len.
    tvm_ffi_call(kernels_.tvm_function(module_, "ragged_run"), device_, float_workspace_,
        int_workspace_, plan_info_, q, k, v, qo_indptr, qo_indptr, out, maybe_lse,
        /*mask_mode=*/std::int64_t{1}, /*layout=*/std::int64_t{0},
        /*window_left=*/std::int64_t{-1}, /*enable_pdl=*/true, none, none, none,
        /*maybe_scale_v=*/none, /*logits_soft_cap=*/0.0, sm_scale, /*scale_v_scalar=*/1.0,
        /*token_pos_in_items_len=*/std::int64_t{0});
    return;
  }
  // FA2: custom mask and its indptr, ALiBi slopes, the multi-item scoring
  // pointers, K/V scale factors, logits_soft_cap, sm_scale, rope_rcp_scale
  // and rope_rcp_theta (wrapper defaults 1.0 and 1e4), token_pos_in_items_len.
  tvm_ffi_call(kernels_.tvm_function(module_, "ragged_run"), device_, float_workspace_,
      int_workspace_, plan_info_, q, k, v, qo_indptr, qo_indptr, out, maybe_lse,
      /*mask_mode=*/std::int64_t{1}, /*layout=*/std::int64_t{0},
      /*window_left=*/std::int64_t{-1}, /*enable_pdl=*/true, none, none,
      OwnedTensor{alibi_slopes_}, none, none, none, none, none, 0.0, sm_scale, 1.0, 1.0 / 1e4,
      std::int64_t{0});
}

}  // namespace qvac_grid
