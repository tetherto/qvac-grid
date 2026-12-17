#include "qvac_grid/layers/attention/trtllm_sparse_mla.h"
#include "qvac_grid/kernels/cuda_kernel_capabilities.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
TrtllmSparseMla::TrtllmSparseMla(const PackageKernels& kernels,
    std::int64_t workspace_bytes, std::int64_t max_queries, std::int64_t heads,
    at::Tensor workspace, std::int64_t rope)
    : kernels_(kernels), max_queries_(max_queries), heads_(heads), rope_(rope),
      pdl_(cuda_arch_supports_pdl(kernels.device_index())) {
  if (workspace_bytes <= 0 || max_queries <= 0 || heads <= 0 || rope < 0 ||
      max_queries > std::numeric_limits<std::int32_t>::max() / heads)
    throw std::invalid_argument("TRT-LLM sparse MLA requires positive workspace and query/head capacity");
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, kernels.device_index()));
  const auto opts = at::TensorOptions().device(at::Device(at::kCUDA, kernels.device_index())).dtype(at::kByte);
  if (workspace.defined() && (workspace.scalar_type() != at::kByte || !workspace.is_contiguous() ||
      workspace.device() != opts.device() || workspace.numel() < workspace_bytes))
    throw std::invalid_argument("TRT-LLM sparse MLA shared workspace must be contiguous bytes on its device");
  workspace_ = workspace.defined() ? std::move(workspace) : at::empty({workspace_bytes}, opts);
  // FlashInfer utils.get_trtllm_gen_multi_ctas_kv_counter_bytes. Kernels
  // reset their semaphores on completion; zero only at allocation.
  const auto counter_queries = std::max(std::int64_t{8192}, max_queries);
  counters_ = at::zeros({((std::max(counter_queries * heads, std::int64_t{sms_}) + 7) / 8) * 8 * 4}, opts);
  function_ = kernels.tvm_function("trtllm_fmha", "trtllm_paged_attention_decode");
}

at::Tensor TrtllmSparseMla::forward(const at::Tensor& q, const at::Tensor& cache,
    const at::Tensor& topk, const at::Tensor& lengths, std::int64_t max_len, double scale) const {
  const auto device = workspace_.device();
  if (!q.defined() || q.dim() != 3 || q.size(0) <= 0 || q.size(0) > max_queries_ ||
      q.size(1) != heads_ || q.size(2) <= rope_ || !q.is_contiguous() ||
      (q.scalar_type() != at::kBFloat16 && q.scalar_type() != at::kFloat8_e4m3fn) ||
      q.device() != device || cache.device() != device || cache.dim() != 4 ||
      cache.size(1) != 1 || (cache.size(2) != 32 && cache.size(2) != 64) || cache.size(3) != q.size(2) ||
      cache.scalar_type() != q.scalar_type() || !cache.is_contiguous() ||
      topk.device() != device || topk.scalar_type() != at::kInt || topk.dim() != 2 ||
      topk.size(0) != q.size(0) || topk.size(1) <= 0 || !topk.is_contiguous() ||
      lengths.device() != device || lengths.scalar_type() != at::kInt ||
      lengths.dim() != 1 || lengths.numel() != q.size(0) || !lengths.is_contiguous() ||
      max_len <= 0 || !std::isfinite(scale) || scale <= 0)
    throw std::invalid_argument("TRT-LLM sparse MLA requires matching contiguous BF16/FP8 Q/KV rows, physical int32 top-k and sequence lengths within capacity");
  // The page table is padded to a multiple of 4 columns; padded columns
  // remain -1.
  const auto width = (topk.size(1) + 3) / 4 * 4;
  // Aligned top-k feeds the kernel as is with the RoPE layout (the NoPE
  // metadata kernel below rewrites the table, so it keeps its own copy).
  at::Tensor table = topk;
  if (width != topk.size(1) || !rope_) {
    table = at::full({topk.size(0), width}, -1, topk.options());
    table.narrow(1, 0, topk.size(1)).copy_(topk);
  }
  // Output rows are the latent (value) width: the query minus its RoPE part.
  auto output = at::empty({q.size(0), q.size(1), q.size(2) - rope_}, q.options().dtype(at::kBFloat16));
  const auto none = nullptr;
  const auto run = [&](const auto& top_k_lens) {
    // TRT-LLM-gen MLA decode: one query per sequence and default softmax
    // selection, without tuning.
    tvm_ffi_call(function_, device, output, none, q, cache, cache, workspace_, counters_,
        table.unsqueeze(1), lengths, std::int64_t{1}, max_len, scale, 1.0,
        -1.0, std::int64_t{-1}, std::int64_t{0}, q.size(0), std::int64_t{-1}, width,
        std::int64_t{sms_}, pdl_, workspace_.numel(), none, none, none, none, none,
        true, none, 1.0, std::int64_t{0}, std::int64_t{0}, false, top_k_lens,
        std::int64_t{0}, none);
  };
  // Per-row sparse lengths apply only to the NoPE layout (qk_rope_head_dim == 0).
  if (rope_) {
    run(none);
    return output;
  }
  auto active = at::empty({q.size(0)}, lengths.options());
  std::int64_t block = 1;
  while (block < width) block *= 2;
  TritonLaunchArgs args;
  args.pointer(table).pointer(active).constexpr_int(width).constexpr_int(width).constexpr_int(block);
  kernels_.launch_triton("prepare_trtllm_nope_sparse_metadata_kernel", args,
      "{'num_warps': 8, 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(q.size(0)), 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device.index()).stream()));
  run(active);
  return output;
}
}  // namespace qvac_grid
