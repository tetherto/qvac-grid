#include "qvac_grid/layers/attention/kv_indices.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
std::int64_t cuda_graph_kv_indices_capacity(std::int64_t max_num_tokens,
                                          std::int64_t max_context_len) {
  // FlashInferAttnBackend / TritonAttnBackend graph state:
  // max_num_tokens * max_context_len. Prefix sharing saves physical KV slots,
  // but each request still contributes its full history to the CSR.
  if (max_num_tokens <= 0 || max_context_len <= 0)
    throw std::invalid_argument("CUDA graph KV index dimensions must be positive");
  if (max_num_tokens > std::numeric_limits<std::int64_t>::max() / max_context_len)
    throw std::overflow_error("CUDA graph KV index capacity exceeds int64");
  return max_num_tokens * max_context_len;
}

void create_kv_indptr(const at::Tensor& lengths, const at::Tensor& indptr) {
  if (!lengths.is_cuda() || indptr.device() != lengths.device() ||
      indptr.scalar_type() != at::kInt || indptr.numel() != lengths.numel() + 1)
    throw std::invalid_argument("KV indptr requires device lengths and an int32 batch+1 output");
  indptr.narrow(0, 0, 1).zero_();
  auto tail = indptr.narrow(0, 1, lengths.numel());
  at::cumsum_out(tail, lengths, 0, at::kInt);
}

std::int64_t kv_index_token_blocks(std::int64_t table_width,
                                   std::int64_t kv_lens_sum,
                                   std::int64_t batch_size) {
  // sglang.kernels.ops.attention.kv_indices: SPEC_KV_INDEX_BLOCKS_MIN_CONTEXT,
  // _MIN_TOKENS_PER_BLOCK and _TARGET_PROGRAMS.
  constexpr std::int64_t min_context = 32768, min_tokens_per_block = 8192,
                         target_programs = 512;
  if (table_width < min_context || batch_size <= 0) return 1;
  const auto width = kv_lens_sum < 0 ? table_width : std::min(kv_lens_sum, table_width);
  const auto cap = (width + min_tokens_per_block - 1) / min_tokens_per_block;
  const auto want = target_programs / batch_size;
  return std::max<std::int64_t>(1, std::min(cap, want));
}

void create_flashinfer_kv_indices(const PackageKernels& kernels,
    const at::Tensor& table, const at::Tensor& requests,
    const at::Tensor& lengths, const at::Tensor& indptr,
    const at::Tensor& indices, const at::Tensor& starts,
    std::int64_t kv_lens_sum) {
  if (!table.is_cuda() || table.dim() != 2 || table.stride(1) != 1 ||
      requests.dim() != 1 || lengths.numel() != requests.numel() ||
      indptr.numel() < requests.numel() ||
      (indices.scalar_type() != at::kInt && indices.scalar_type() != at::kLong))
    throw std::invalid_argument("KV indices require a device request table, request rows, lengths and int32/int64 output");
  for (const auto* tensor : {&requests, &lengths, &indptr, &indices})
    if (tensor->device() != table.device() || !tensor->is_contiguous())
      throw std::invalid_argument("KV index inputs must be contiguous on the request table device");
  if (starts.defined() && (starts.device() != table.device() ||
      !starts.is_contiguous() || starts.numel() != requests.numel()))
    throw std::invalid_argument("KV start offsets must match request rows");
  if (!requests.numel()) return;
  const c10::cuda::CUDAGuard guard(table.device());
  // TOKEN_BLOCK_PARALLEL: the programs of a request stride over its copy loop
  // together on a (batch, blocks) grid; one block is the 1D launch.
  const auto blocks = kv_index_token_blocks(table.size(1), kv_lens_sum, requests.numel());
  TritonLaunchArgs args;
  args.pointer(table).pointer(requests).pointer(lengths).pointer(indptr);
  if (starts.defined()) args.pointer(starts); else args.none();
  args.pointer(indices).integer(table.stride(0)).constexpr_int(1)
      .constexpr_bool(blocks > 1).none();
  kernels.launch_triton("sglang.kernels.ops.attention.kv_indices.create_flashinfer_kv_indices_triton",
      args, "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(requests.numel()), static_cast<std::uint32_t>(blocks), 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(table.get_device()).stream()));
}

at::Tensor create_flashattention_page_table(const at::Tensor& table,
    const at::Tensor& requests, std::int64_t max_seq_len, std::int64_t page_size) {
  if (table.dim() != 2 || max_seq_len < 0 || max_seq_len > table.size(1) || page_size <= 0)
    throw std::invalid_argument("FA3 page table exceeds request table capacity");
  return at::floor_divide(table.slice(1, 0, max_seq_len, page_size)
      .index_select(0, requests.to(at::kLong)), page_size).to(at::kInt);
}

void update_flashattention_decode_metadata(const PackageKernels& kernels,
    const at::Tensor& table, const at::Tensor& requests,
    const at::Tensor& lengths, const at::Tensor& cache_lengths,
    const at::Tensor& cu_k, const at::Tensor& pages, std::int64_t page_size) {
  if (!table.is_cuda() || table.dim() != 2 || requests.dim() != 1 ||
      lengths.dim() != 1 || lengths.numel() != requests.numel() ||
      cache_lengths.numel() != requests.numel() ||
      cu_k.numel() != requests.numel() + 1 || pages.dim() != 2 ||
      pages.size(0) != requests.numel() || page_size <= 0 ||
      (page_size & (page_size - 1)) ||
      pages.size(1) > (table.size(1) + page_size - 1) / page_size)
    throw std::invalid_argument("FA3 decode metadata requires matching device request rows and power-of-two pages");
  for (const auto* t : {&requests, &lengths, &cache_lengths, &cu_k, &pages})
    if (t->device() != table.device())
      throw std::invalid_argument("FA3 decode metadata must share the request table device");
  for (const auto* t : {&cache_lengths, &cu_k, &pages})
    if (t->scalar_type() != at::kInt)
      throw std::invalid_argument("FA3 decode metadata outputs must be int32");
  const c10::cuda::CUDAGuard guard(table.device());
  const auto cols = page_size == 1 ? 256 : 128;
  TritonLaunchArgs args;
  args.pointer(lengths).integer(lengths.stride(0))
      .pointer(table).integer(table.stride(0)).integer(table.stride(1))
      .pointer(requests).integer(requests.stride(0))
      .pointer(cache_lengths).integer(cache_lengths.stride(0))
      .pointer(cu_k).integer(cu_k.stride(0))
      .pointer(pages).integer(pages.stride(0)).integer(pages.stride(1))
      .none().integer(0).integer(0)  // SWA table
      .none().integer(0)           // full-to-SWA mapping
      .none().integer(0).none().integer(0)  // virtual-to-physical mappings
      .integer(requests.numel()).integer(pages.size(1))
      .constexpr_int(page_size).constexpr_int(0).constexpr_int(cols)
      .constexpr_bool(false).constexpr_bool(false);
  kernels.launch_triton("sglang.kernels.ops.attention.metadata._fused_decode_metadata_kernel",
      args, "{'num_warps': " + std::to_string(cols / 32) +
          ", 'num_stages': 3, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(requests.numel()),
       static_cast<std::uint32_t>((pages.size(1) + cols - 1) / cols), 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(table.get_device()).stream()));
}
}  // namespace qvac_grid
