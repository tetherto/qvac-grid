#include "qvac_grid/layers/attention/trtllm_ragged_attention.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <cmath>
#include <stdexcept>

namespace qvac_grid {
TrtllmRaggedAttention::TrtllmRaggedAttention(const PackageKernels& kernels,
    at::Tensor workspace) : workspace_(std::move(workspace)) {
  if (!workspace_.defined() || !workspace_.is_cuda() || workspace_.dim() != 1 ||
      workspace_.scalar_type() != at::kByte || workspace_.numel() <= 0 ||
      !workspace_.is_contiguous() || workspace_.get_device() != kernels.device_index())
    throw std::invalid_argument("TRT-LLM ragged attention requires a contiguous CUDA byte workspace on the kernel device");
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, kernels.device_index()));
  function_ = kernels.tvm_function("trtllm_fmha", "trtllm_ragged_attention");
}
at::Tensor TrtllmRaggedAttention::forward(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& lengths, const at::Tensor& cu_q,
    const at::Tensor& cu_k, std::int64_t max_q, std::int64_t max_k, double scale) const {
  const auto device = workspace_.device();
  if (!q.defined() || !k.defined() || !v.defined() || q.dim() != 3 || k.dim() != 3 ||
      v.dim() != 3 || q.size(0) <= 0 || k.size(0) <= 0 || k.size(0) != v.size(0) ||
      q.size(1) <= 0 || q.size(1) != k.size(1) || k.size(1) != v.size(1) ||
      q.size(2) != k.size(2) ||
      !((q.size(2) == 128 && v.size(2) == 128) ||
        (q.size(2) == 192 && v.size(2) == 128) || (q.size(2) == 256 && v.size(2) == 256)) ||
      q.device() != device || k.device() != device || v.device() != device ||
      q.scalar_type() != at::kBFloat16 || k.scalar_type() != q.scalar_type() || v.scalar_type() != q.scalar_type() ||
      q.stride(-1) != 1 || k.stride(-1) != 1 || v.stride(-1) != 1 ||
      !lengths.defined() || lengths.device() != device || lengths.scalar_type() != at::kInt ||
      lengths.dim() != 1 || lengths.numel() <= 0 || !lengths.is_contiguous() ||
      !cu_q.defined() || !cu_k.defined() || cu_q.device() != device || cu_k.device() != device ||
      cu_q.scalar_type() != at::kInt || cu_k.scalar_type() != at::kInt ||
      cu_q.dim() != 1 || cu_k.dim() != 1 || cu_q.numel() != lengths.numel()+1 ||
      cu_k.numel() != cu_q.numel() || !cu_q.is_contiguous() || !cu_k.is_contiguous() ||
      max_q <= 0 || max_k <= 0 || !std::isfinite(scale) || scale <= 0)
    throw std::invalid_argument("TRT-LLM ragged attention requires packed BF16 MHA and matching int32 row lengths/indptrs");
  auto output = at::empty({q.size(0), q.size(1), v.size(2)}, q.options());
  const auto none = nullptr;
  // Scalar bmm1_scale stays in natural-log units; the FlashInfer wrapper
  // multiplies by log2(e) only for tensor-valued scales. Disable PDL as DSA does.
  tvm_ffi_call(function_, device, output, q, k, v, workspace_, lengths,
      max_q, max_k, scale, 1.0, 1.0, lengths.numel(), std::int64_t{-1},
      cu_q, cu_k, std::int64_t{sms_}, false, true, workspace_.numel(),
      none, none, none, none, none, none, none, none, none,
      std::int64_t{0}, std::int64_t{0}, std::int64_t{0}, std::int64_t{0});
  return output;
}
}  // namespace qvac_grid
