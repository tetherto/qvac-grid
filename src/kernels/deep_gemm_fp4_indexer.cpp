// Host side of DeepGEMM's MXFP4 index logits kernels on SM100/SM103:
// instantiation, shared memory sizing, TMA descriptors and launch. The sidecar
// compiles the kernels at run time.
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/triton_cubin.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <mutex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace qvac_grid {
namespace {

constexpr std::int64_t kSm100SharedCapacity = 232448;  // SM100ArchSpec::smem_capacity
constexpr std::int64_t kIndexHeadDim = 128;            // logical FP4 values per row
constexpr std::int64_t kIndexRowBytes = kIndexHeadDim / 2;
constexpr std::int64_t kIndexSlotBytes = kIndexRowBytes + 4;  // payload + packed ue8m0
// KV tokens per split of the dense logits kernel.
constexpr std::int64_t kBf16SplitKv = 384;
// Sparse logits kernel geometry.
constexpr std::int64_t kSparseHeads = 32;
constexpr std::int64_t kSparseBlockQ = 2;

std::int64_t ceil_div(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }
std::int64_t align_up(std::int64_t a, std::int64_t b) { return ceil_div(a, b) * b; }

void check(CUresult result, const char* what) {
  if (result == CUDA_SUCCESS) return;
  const char* name = nullptr;
  const char* message = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &message);
  throw std::runtime_error(std::string(what) + ": " + (name ? name : "CUDA_ERROR") + ": " +
                           (message ? message : "unknown CUDA driver error"));
}

CUtensorMapSwizzle swizzle_of(std::int64_t mode) {
  switch (mode) {
    case 0: case 16: return CU_TENSOR_MAP_SWIZZLE_NONE;
    case 32: return CU_TENSOR_MAP_SWIZZLE_32B;
    case 64: return CU_TENSOR_MAP_SWIZZLE_64B;
    case 128: return CU_TENSOR_MAP_SWIZZLE_128B;
    default: throw std::invalid_argument("unsupported DeepGEMM TMA swizzle");
  }
}

// 2D/3D TMA descriptors: dims and box count elements of type (4-bit for
// packed FP4); strides count bytes.
CUtensorMap encode(const void* base, CUtensorMapDataType type, std::uint32_t rank,
                   const std::array<std::uint64_t, 3>& dims,
                   const std::array<std::uint64_t, 2>& strides_bytes,
                   const std::array<std::uint32_t, 3>& box, std::int64_t swizzle) {
  if (reinterpret_cast<std::uintptr_t>(base) % 16)
    throw std::invalid_argument("DeepGEMM TMA base must be 16-byte aligned");
  for (std::uint32_t i = 0; i + 1 < rank; ++i)
    if (strides_bytes[i] % 16) throw std::invalid_argument("DeepGEMM TMA stride must be 16-byte aligned");
  CUtensorMap map{};
  constexpr cuuint32_t element_strides[3] = {1, 1, 1};
  check(cuTensorMapEncodeTiled(&map, type, rank, const_cast<void*>(base),
                               reinterpret_cast<const cuuint64_t*>(dims.data()),
                               reinterpret_cast<const cuuint64_t*>(strides_bytes.data()),
                               reinterpret_cast<const cuuint32_t*>(box.data()), element_strides,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle_of(swizzle),
                               CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
        "cuTensorMapEncodeTiled(DeepGEMM FP4 index logits)");
  return map;
}

// K-major packed FP4 uses 16U4_ALIGN8B and twice the swizzle width.
CUtensorMap fp4_rows_2d(const void* base, std::int64_t rows, std::int64_t row_stride_bytes,
                        std::int64_t box_rows) {
  const std::int64_t swizzle = kIndexRowBytes;
  return encode(base, CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, 2,
                {static_cast<std::uint64_t>(kIndexHeadDim), static_cast<std::uint64_t>(rows), 0},
                {static_cast<std::uint64_t>(row_stride_bytes), 0},
                {static_cast<std::uint32_t>(swizzle * 2), static_cast<std::uint32_t>(box_rows), 0},
                swizzle);
}

// Unswizzled 2D table of 2- or 4-byte elements.
CUtensorMap plain_2d(const void* base, CUtensorMapDataType type, std::int64_t element_bytes,
                     std::int64_t inner, std::int64_t outer, std::int64_t box_inner,
                     std::int64_t box_outer, std::int64_t outer_stride_elements) {
  return encode(base, type, 2,
                {static_cast<std::uint64_t>(inner), static_cast<std::uint64_t>(outer), 0},
                {static_cast<std::uint64_t>(outer_stride_elements * element_bytes), 0},
                {static_cast<std::uint32_t>(box_inner), static_cast<std::uint32_t>(box_outer), 0}, 0);
}

// Shared memory of the dense logits kernel for packed FP4, MX scales and BF16
// weights.
std::int64_t mqa_logits_smem_fp4(std::int64_t heads, std::int64_t block_q, std::int64_t split_kv,
                                 std::int64_t q_stages, std::int64_t kv_stages,
                                 std::int64_t tmem_stages) {
  const std::int64_t bytes_per_token = kIndexRowBytes;
  const std::int64_t swizzle_alignment = 8 * bytes_per_token;
  const std::int64_t umma_n = align_up(block_q * heads, 8);
  const std::int64_t num_sf_q = align_up(umma_n, 128);
  const std::int64_t num_sf_kv = align_up(split_kv, 128);
  std::int64_t bytes = 0;
  const auto region = [&](std::int64_t size, std::int64_t alignment) {
    bytes = align_up(bytes, alignment) + size;
  };
  region(q_stages * umma_n * bytes_per_token, swizzle_alignment);
  region(kv_stages * split_kv * bytes_per_token, swizzle_alignment);
  region(q_stages * num_sf_q * 4, 128);
  region(kv_stages * num_sf_kv * 4, 128);
  const std::int64_t weight_row = align_up(heads * 2, 16);
  region(q_stages * align_up(block_q * weight_row, 128), 128);
  region(2 * (q_stages + kv_stages + tmem_stages) * 8, 8);
  region(4, 4);
  return align_up(bytes, swizzle_alignment);
}

// Shared memory of the BF16-logits kernel for packed FP4.
std::int64_t bf16_mqa_logits_smem_fp4(std::int64_t heads, std::int64_t block_q,
                                      std::int64_t q_stages, std::int64_t kv_stages,
                                      std::int64_t tmem_stages) {
  const std::int64_t bytes_per_token = kIndexRowBytes;
  const std::int64_t swizzle_alignment = 8 * bytes_per_token;
  const std::int64_t umma_n = align_up(block_q * heads, 8);
  std::int64_t bytes = 0;
  const auto region = [&](std::int64_t size, std::int64_t alignment) {
    bytes = align_up(bytes, alignment) + size;
  };
  region(q_stages * umma_n * bytes_per_token, swizzle_alignment);
  region(kv_stages * kBf16SplitKv * bytes_per_token, swizzle_alignment);
  region(q_stages * align_up(umma_n, 128) * 4, 128);
  region(kv_stages * align_up(kBf16SplitKv, 128) * 4, 128);
  const std::int64_t weight_elements = align_up(heads * 2, 16) / 2;
  region(q_stages * align_up(block_q * weight_elements * 2, 128), 128);
  region((3 * (q_stages + kv_stages) + 2 * tmem_stages) * 8, 8);
  region(4, 4);
  return align_up(bytes, swizzle_alignment);
}

// sizeof(layout::sparse_mqa_logits::SharedStorage<2, sparse_block_kv,
// split_kv, q_stages, kv_stages, tmem_stages, float_e2m1_t>), member by member.
std::int64_t sparse_mqa_logits_smem_fp4(std::int64_t sparse_block_kv, std::int64_t split_kv,
                                        std::int64_t q_stages, std::int64_t kv_stages,
                                        std::int64_t tmem_stages) {
  const std::int64_t bytes_per_token = kIndexRowBytes;
  const std::int64_t swizzle_alignment = 8 * bytes_per_token;
  const std::int64_t qh = kSparseBlockQ * kSparseHeads;
  std::int64_t bytes = 0;
  const auto region = [&](std::int64_t size, std::int64_t alignment) {
    bytes = align_up(bytes, alignment) + size;
  };
  region(q_stages * qh * bytes_per_token, swizzle_alignment);      // q
  region(kv_stages * split_kv * bytes_per_token, swizzle_alignment);  // kv
  region(q_stages * align_up(qh, 128) * 4, 128);                    // sf_q
  region(kv_stages * split_kv * 4, 128);                            // sf_kv
  region(q_stages * qh * 2, 128);                                   // weights
  region(kv_stages * (split_kv / sparse_block_kv) * 8, 16);         // kv_block_infos
  region(q_stages * 12, 16);                                        // q_blocks
  region(kv_stages * 16, 16);                                       // kv_split_headers
  region((3 * q_stages + 4 * kv_stages + 2 * tmem_stages) * 8, 8);  // barriers
  region(4, 4);                                                     // tmem_ptr_in_smem
  return align_up(bytes, swizzle_alignment);
}

// get_sparse_mqa_split_kv for packed FP4.
constexpr std::int64_t kSparseSplitKv = 640;

void require(bool ok, const char* message) {
  if (!ok) throw std::invalid_argument(message);
}

CUstream current_stream(int device) {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device).stream());
}

}  // namespace

void DeepGemmAot::require_sm100_fp4_indexer(const char* operation) const {
  if (arch_major_ != 10)
    throw std::runtime_error(std::string("DeepGEMM ") + operation +
                             " exists for SM100-family devices only (arch major 10)");
}

at::Tensor DeepGemmAot::fp8_fp4_mqa_logits(
    const at::Tensor& q, const at::Tensor& q_sf, const at::Tensor& kv,
    const at::Tensor& kv_sf, const at::Tensor& weights,
    const at::Tensor& key_start, const at::Tensor& key_end, std::int64_t max_seqlen_k) {
  require_sm100_fp4_indexer("fp8_fp4_mqa_logits");
  const auto on = [&](const at::Tensor& t) { return t.is_cuda() && t.get_device() == device_index_; };
  require(on(q) && on(q_sf) && on(kv) && on(kv_sf) && on(weights) && on(key_start) && on(key_end),
          "DeepGEMM fp8_fp4_mqa_logits tensors must be on the DeepGEMM device");
  require(q.scalar_type() == at::kChar && q.dim() == 3 && q.size(2) == kIndexRowBytes && q.is_contiguous(),
          "fp8_fp4_mqa_logits: q must be contiguous packed FP4 int8 [rows, heads, 64]");
  const std::int64_t rows = q.size(0), heads = q.size(1);
  require(rows > 0 && heads > 0 && heads <= 128 && heads % 4 == 0 && 128 % heads == 0,
          "fp8_fp4_mqa_logits: unsupported head count");
  require(q_sf.scalar_type() == at::kInt && q_sf.sizes() == at::IntArrayRef({rows, heads}) && q_sf.is_contiguous(),
          "fp8_fp4_mqa_logits: q_sf must be contiguous int32 [rows, heads]");
  require(kv.scalar_type() == at::kChar && kv.dim() == 2 && kv.size(1) == kIndexRowBytes && kv.is_contiguous() &&
              kv.size(0) > 0,
          "fp8_fp4_mqa_logits: kv must be contiguous packed FP4 int8 [n, 64]");
  const std::int64_t n = kv.size(0);
  require(kv_sf.scalar_type() == at::kInt && kv_sf.dim() == 1 && kv_sf.size(0) == n && kv_sf.is_contiguous(),
          "fp8_fp4_mqa_logits: kv_sf must be contiguous int32 [n]");
  require(weights.scalar_type() == at::kBFloat16 && weights.sizes() == at::IntArrayRef({rows, heads}) &&
              weights.stride(1) == 1,
          "fp8_fp4_mqa_logits: weights must be bf16 [rows, heads]");
  for (const auto* t : {&key_start, &key_end})
    require(t->scalar_type() == at::kInt && t->dim() == 1 && t->size(0) == rows && t->is_contiguous(),
            "fp8_fp4_mqa_logits: key bounds must be contiguous int32 [rows]");
  require(max_seqlen_k > 0 && max_seqlen_k <= std::numeric_limits<std::uint32_t>::max() &&
              n <= std::numeric_limits<std::uint32_t>::max(),
          "fp8_fp4_mqa_logits: compressed logits need 0 < max_seqlen_k < 2^32");

  // The dense kernel with a 384-token split, MX scales, BF16 weights and
  // logits, without cleaning or scheduling.
  const std::int64_t block_q = 128 / heads;
  const std::int64_t umma_n = align_up(block_q * heads, 8);
  constexpr std::int64_t q_stages = 2, kv_stages = 8, tmem_stages = 3;
  constexpr std::int64_t specialized = 128, math = (kBf16SplitKv / 128) * 128;
  const std::int64_t shared = bf16_mqa_logits_smem_fp4(heads, block_q, q_stages, kv_stages, tmem_stages);
  require(shared <= kSm100SharedCapacity, "fp8_fp4_mqa_logits exceeds SM100 shared memory");
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const std::array<std::int64_t, 2> key{heads, block_q};
    auto found = fp4_mqa_logits_kernels_.find(key);
    if (found == fp4_mqa_logits_kernels_.end()) {
      auto& kernel = compile("deep_gemm/impls/sm100_mqa_logits.cuh", "sm100_mqa_logits",
          {std::to_string(heads), std::to_string(kIndexHeadDim), "false",
           std::to_string(block_q), std::to_string(kBf16SplitKv), std::to_string(umma_n),
           std::to_string(q_stages), std::to_string(kv_stages), std::to_string(tmem_stages),
           std::to_string(num_sms_), std::to_string(specialized), std::to_string(math),
           "cutlass::float_e2m1_t"},
          specialized + math, 1, shared);
      found = fp4_mqa_logits_kernels_.emplace(key,
          CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
    }
    compiled = found->second;
  }

  const std::int64_t stride = align_up(align_up(max_seqlen_k, kBf16SplitKv), 1024 / 2);
  auto logits = at::empty({align_up(rows, block_q), stride}, q.options().dtype(at::kBFloat16))
                    .narrow(0, 0, rows).narrow(1, 0, max_seqlen_k);
  const auto map_q = fp4_rows_2d(q.data_ptr(), rows * heads, q.stride(1), block_q * heads);
  const std::int64_t kv_tma_tokens = kBf16SplitKv % 256 == 0 ? 256 : 128;
  const auto map_kv = fp4_rows_2d(kv.data_ptr(), n, kv.stride(0), kv_tma_tokens);
  // make_tma_2d_desc(sf_kv, aligned n, 1, tokens, 1, stride 0)
  const auto map_sf_kv = encode(kv_sf.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 2,
      {static_cast<std::uint64_t>(align_up(n, 4)), 1, 0}, {0, 0},
      {static_cast<std::uint32_t>(kv_tma_tokens), 1, 0}, 0);
  const auto map_sf_q = plain_2d(q_sf.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 4, heads, rows,
                                 heads, block_q, q_sf.stride(0));
  const auto map_weights = plain_2d(weights.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, heads, rows,
                                    align_up(heads * 2, 16) / 2, block_q, weights.stride(0));
  std::uint32_t rows_u32 = static_cast<std::uint32_t>(rows), n_u32 = static_cast<std::uint32_t>(n);
  std::uint32_t stride_u32 = static_cast<std::uint32_t>(stride);
  void* start = key_start.data_ptr();
  void* end = key_end.data_ptr();
  void* schedule = nullptr;
  void* out = logits.data_ptr();
  compiled.kernel->launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&rows_u32, &n_u32, &stride_u32, &start, &end, &schedule, &out,
       const_cast<CUtensorMap*>(&map_q), const_cast<CUtensorMap*>(&map_sf_q),
       const_cast<CUtensorMap*>(&map_kv), const_cast<CUtensorMap*>(&map_sf_kv),
       const_cast<CUtensorMap*>(&map_weights)},
      current_stream(device_index_), compiled.shared_bytes);
  return logits;
}

at::Tensor DeepGemmAot::fp8_fp4_paged_mqa_logits(
    const at::Tensor& q, const at::Tensor& q_sf, const at::Tensor& index_cache,
    std::int64_t page_kv, const at::Tensor& weights, const at::Tensor& context_lengths,
    const at::Tensor& block_table, const at::Tensor& schedule, std::int64_t max_context_length) {
  require_sm100_fp4_indexer("fp8_fp4_paged_mqa_logits");
  const auto on = [&](const at::Tensor& t) { return t.is_cuda() && t.get_device() == device_index_; };
  require(on(q) && on(q_sf) && on(index_cache) && on(weights) && on(context_lengths) &&
              on(block_table) && on(schedule),
          "DeepGEMM fp8_fp4_paged_mqa_logits tensors must be on the DeepGEMM device");
  require(q.scalar_type() == at::kChar && q.dim() == 4 && q.size(3) == kIndexRowBytes && q.is_contiguous(),
          "fp8_fp4_paged_mqa_logits: q must be contiguous packed FP4 int8 [B, next_n, heads, 64]");
  const std::int64_t batch = q.size(0), next_n = q.size(1), heads = q.size(2);
  require(batch > 0 && next_n >= 1 && heads > 0 && heads <= 128 && heads % 4 == 0 && 128 % heads == 0,
          "fp8_fp4_paged_mqa_logits: unsupported batch/head geometry");
  require(q_sf.scalar_type() == at::kInt && q_sf.sizes() == at::IntArrayRef({batch, next_n, heads}) &&
              q_sf.is_contiguous(),
          "fp8_fp4_paged_mqa_logits: q_sf must be contiguous int32 [B, next_n, heads]");
  require(page_kv == 32 || page_kv == 64 || page_kv == 128, "fp8_fp4_paged_mqa_logits: page_kv must be 32, 64 or 128");
  require(index_cache.scalar_type() == at::kByte && index_cache.dim() == 2 && index_cache.stride(1) == 1 &&
              index_cache.size(1) >= page_kv * kIndexSlotBytes && index_cache.stride(0) % 4 == 0,
          "fp8_fp4_paged_mqa_logits: index cache must be uint8 [pages, page_kv * 68]");
  require(weights.scalar_type() == at::kBFloat16 && weights.sizes() == at::IntArrayRef({batch * next_n, heads}) &&
              weights.stride(1) == 1,
          "fp8_fp4_paged_mqa_logits: weights must be bf16 [B * next_n, heads]");
  require(context_lengths.scalar_type() == at::kInt && context_lengths.sizes() == at::IntArrayRef({batch, next_n}) &&
              context_lengths.is_contiguous(),
          "fp8_fp4_paged_mqa_logits: context lengths must be contiguous int32 [B, next_n]");
  require(block_table.scalar_type() == at::kInt && block_table.dim() == 2 && block_table.size(0) == batch &&
              block_table.stride(1) == 1,
          "fp8_fp4_paged_mqa_logits: block table must be int32 [B, pages]");
  require(schedule.scalar_type() == at::kInt && schedule.sizes() == at::IntArrayRef({num_sms_ + 1, 2}) &&
              schedule.is_contiguous(),
          "fp8_fp4_paged_mqa_logits: schedule must be int32 [num_sms + 1, 2]");
  require(max_context_length > 0, "fp8_fp4_paged_mqa_logits: max_context_length must be positive");

  // sm100_paged_mqa_logits uses 256-token splits, 16 splits per chunk,
  // three Q stages, ten KV stages and two math warpgroups for FP4.
  constexpr std::int64_t split_kv = 256, splits_per_chunk = 16;
  constexpr std::int64_t q_stages = 3, kv_stages = 10, specialized = 128, math = 256;
  const std::int64_t block_q = 128 / heads;
  const std::int64_t shared = mqa_logits_smem_fp4(heads, block_q, split_kv, q_stages, kv_stages, 3);
  require(shared <= kSm100SharedCapacity, "fp8_fp4_paged_mqa_logits exceeds SM100 shared memory");
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const std::array<std::int64_t, 3> key{next_n, heads, page_kv};
    auto found = fp4_paged_mqa_logits_kernels_.find(key);
    if (found == fp4_paged_mqa_logits_kernels_.end()) {
      auto& kernel = compile("deep_gemm/impls/sm100_mqa_logits.cuh", "sm100_paged_mqa_logits",
          {std::to_string(next_n), std::to_string(heads), std::to_string(kIndexHeadDim),
           std::to_string(page_kv), "true", "true", "false",
           std::to_string(q_stages), std::to_string(kv_stages),
           std::to_string(split_kv), std::to_string(splits_per_chunk),
           std::to_string(specialized), std::to_string(math),
           "cutlass::float_e2m1_t", "cutlass::bfloat16_t", "__nv_bfloat16"},
          specialized + math, 1, shared);
      found = fp4_paged_mqa_logits_kernels_.emplace(key,
          CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
    }
    compiled = found->second;
  }

  const std::int64_t rows = batch * next_n;
  const std::int64_t stride = align_up(align_up(max_context_length, split_kv), 1024 / 2);
  auto logits = at::empty({rows, stride}, q.options().dtype(at::kBFloat16)).narrow(1, 0, max_context_length);
  const std::int64_t pages = index_cache.size(0), page_bytes = index_cache.stride(0);
  const auto map_q = fp4_rows_2d(q.data_ptr(), rows * heads, q.stride(2), block_q * heads);
  // make_tma_3d_desc(kv_cache, D, page_kv, pages, D, page_kv, 1, 64, page bytes)
  const std::int64_t swizzle = kIndexRowBytes;
  const auto map_kv = encode(index_cache.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN8B, 3,
      {static_cast<std::uint64_t>(kIndexHeadDim), static_cast<std::uint64_t>(page_kv),
       static_cast<std::uint64_t>(pages)},
      {static_cast<std::uint64_t>(kIndexRowBytes), static_cast<std::uint64_t>(page_bytes)},
      {static_cast<std::uint32_t>(swizzle * 2), static_cast<std::uint32_t>(page_kv), 1}, swizzle);
  const auto* scale_base = index_cache.data_ptr<std::uint8_t>() + page_kv * kIndexRowBytes;
  const auto map_sf_kv = plain_2d(scale_base, CU_TENSOR_MAP_DATA_TYPE_INT32, 4, page_kv, pages,
                                  page_kv, 1, page_bytes / 4);
  const auto map_sf_q = plain_2d(q_sf.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 4, heads, rows,
                                 heads, block_q, q_sf.stride(1));
  const auto map_weights = plain_2d(weights.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, heads, rows,
                                    align_up(heads * 2, 16) / 2, block_q, weights.stride(0));
  std::uint32_t rows_u32 = static_cast<std::uint32_t>(rows);
  std::uint32_t stride_u32 = static_cast<std::uint32_t>(stride);
  std::uint32_t table_stride_u32 = static_cast<std::uint32_t>(block_table.stride(0));
  void* lengths = context_lengths.data_ptr();
  void* out = logits.data_ptr();
  void* table = block_table.data_ptr();
  void* indices = nullptr;
  void* meta = schedule.data_ptr();
  compiled.kernel->launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&rows_u32, &stride_u32, &table_stride_u32, &lengths, &out, &table, &indices, &meta,
       const_cast<CUtensorMap*>(&map_q), const_cast<CUtensorMap*>(&map_sf_q),
       const_cast<CUtensorMap*>(&map_kv), const_cast<CUtensorMap*>(&map_sf_kv),
       const_cast<CUtensorMap*>(&map_weights)},
      current_stream(device_index_), compiled.shared_bytes);
  return logits;
}

at::Tensor DeepGemmAot::get_paged_sparse_mqa_logits_metadata(
    const at::Tensor& context_lengths, const at::Tensor& block_table,
    const at::Tensor& request_ids, std::int64_t page_kv,
    const at::Tensor& sparse_blocks, std::int64_t sparse_block_kv) {
  require_sm100_fp4_indexer("get_paged_sparse_mqa_logits_metadata");
  const auto on = [&](const at::Tensor& t) { return t.is_cuda() && t.get_device() == device_index_; };
  require(on(context_lengths) && on(block_table) && on(request_ids) && on(sparse_blocks),
          "DeepGEMM sparse MQA metadata tensors must be on the DeepGEMM device");
  require(sparse_blocks.scalar_type() == at::kInt && sparse_blocks.dim() == 2 && sparse_blocks.is_contiguous(),
          "sparse MQA metadata: block ids must be contiguous int32 [rows, blocks]");
  const std::int64_t rows = sparse_blocks.size(0), blocks = sparse_blocks.size(1);
  require(rows > 0 && rows <= (std::int64_t{1} << 20), "sparse MQA metadata: 0 < rows <= 2^20");
  require(blocks > 0 && blocks % 4 == 0 && blocks <= 4096, "sparse MQA metadata: block count must be a positive multiple of 4, at most 4096");
  require(sparse_block_kv == 8 || sparse_block_kv == 16, "sparse MQA metadata: sparse block must be 8 or 16");
  require(page_kv > 0 && page_kv % sparse_block_kv == 0, "sparse MQA metadata: page_kv must be a multiple of the sparse block");
  require(context_lengths.numel() == rows && context_lengths.scalar_type() == at::kInt &&
              context_lengths.is_contiguous(),
          "sparse MQA metadata: context lengths must be contiguous int32 [rows]");
  require(block_table.dim() == 2 && block_table.size(0) == rows && block_table.size(1) > 0 &&
              block_table.scalar_type() == at::kInt && block_table.stride(1) == 1 &&
              block_table.stride(0) <= std::numeric_limits<std::uint32_t>::max(),
          "sparse MQA metadata: block table must be int32 [rows, pages]");
  require(request_ids.dim() == 1 && request_ids.size(0) == rows && request_ids.scalar_type() == at::kInt &&
              request_ids.is_contiguous(),
          "sparse MQA metadata: request ids must be contiguous int32 [rows]");

  // Bytes of the paged sparse kernel's schedule metadata.
  const std::int64_t blocks_per_split = kSparseSplitKv / sparse_block_kv;
  const std::int64_t split_bytes = 16 + blocks_per_split * 8;  // KVSplitHeader + KVBlockInfo[]
  const std::int64_t max_splits = rows * ceil_div(blocks, blocks_per_split);
  const std::int64_t max_entries = align_up(max_splits, num_sms_);
  require(max_entries <= std::numeric_limits<std::uint32_t>::max(), "sparse MQA metadata: too many splits");
  auto metadata = at::empty({16 + max_splits * split_bytes + max_entries * 16},
                            sparse_blocks.options().dtype(at::kByte));

  // get_sparse_mqa_logits_workspace holds three padded counters and 2^20
  // QBlockInfo entries. Zero it per stream before capture; the last CTA resets
  // counters after each launch.
  const auto stream = c10::cuda::getCurrentCUDAStream(device_index_);
  at::Tensor workspace;
  {
    std::lock_guard lock(mutex_);
    auto& slot = sparse_mqa_workspaces_[reinterpret_cast<std::uintptr_t>(stream.stream())];
    if (!slot.defined()) {
      cudaStreamCaptureStatus status{};
      if (cudaStreamIsCapturing(stream.stream(), &status) != cudaSuccess ||
          status != cudaStreamCaptureStatusNone)
        throw std::runtime_error("the DeepGEMM sparse MQA workspace of a stream must be created before "
                                 "CUDA graph capture (warm the stream up first)");
      slot = at::zeros({384 + (std::int64_t{1} << 20) * 8}, sparse_blocks.options().dtype(at::kByte));
    }
    workspace = slot;
  }

  // launch_sm100_sparse_mqa_logits_metadata (paged, aligned ks).
  constexpr std::int64_t threads = 256, splits_per_entry = 8;
  const std::int64_t ctas = std::min(rows, num_sms_ * 4);
  const std::int64_t merged = kSparseBlockQ * blocks;
  const std::int64_t local_splits = ceil_div(merged, blocks_per_split);
  std::int64_t shared = (kSparseBlockQ * blocks + merged + local_splits) * 4;
  shared += (threads / 32) * 4;
  shared += (1 + threads / 32 * (splits_per_entry + 1)) * 4;
  shared = align_up(shared, 16);
  shared = align_up(shared + align_up((3 + kSparseBlockQ) * 4, 16) + 4, 128);
  require(shared <= kSm100SharedCapacity, "sparse MQA metadata exceeds SM100 shared memory");
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const std::array<std::int64_t, 3> key{blocks, page_kv, sparse_block_kv};
    auto found = sparse_mqa_metadata_kernels_.find(key);
    if (found == sparse_mqa_metadata_kernels_.end()) {
      auto& kernel = compile("deep_gemm/scheduler/sm100_sparse_mqa_logits_metadata.cuh",
          "sched::sparse_mqa_logits::sm100_sparse_mqa_logits_metadata",
          {"true", "false", std::to_string(kSparseBlockQ), std::to_string(kSparseSplitKv),
           std::to_string(sparse_block_kv), std::to_string(blocks), std::to_string(page_kv),
           std::to_string(splits_per_entry), std::to_string(num_sms_), std::to_string(threads)},
          threads, 1, shared);
      found = sparse_mqa_metadata_kernels_.emplace(key,
          CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
    }
    compiled = found->second;
  }
  std::uint32_t rows_u32 = static_cast<std::uint32_t>(rows), kv_tokens = 0;
  std::uint32_t table_stride = static_cast<std::uint32_t>(block_table.stride(0));
  void* start = nullptr;
  void* end = nullptr;
  void* lengths = context_lengths.data_ptr();
  void* table = block_table.data_ptr();
  void* ids = request_ids.data_ptr();
  void* sparse = sparse_blocks.data_ptr();
  void* meta = metadata.data_ptr();
  void* work = workspace.data_ptr();
  compiled.kernel->launch(static_cast<std::uint32_t>(ctas), 1, 1,
      {&rows_u32, &kv_tokens, &start, &end, &lengths, &table, &table_stride, &ids, &sparse, &meta, &work},
      reinterpret_cast<CUstream>(stream.stream()), compiled.shared_bytes);
  return metadata;
}

at::Tensor DeepGemmAot::fp8_fp4_paged_sparse_mqa_logits(
    const at::Tensor& q, const at::Tensor& q_sf, const at::Tensor& index_cache,
    std::int64_t page_kv, const at::Tensor& weights, const at::Tensor& metadata,
    std::int64_t num_max_sparse_blocks, std::int64_t sparse_block_kv) {
  require_sm100_fp4_indexer("fp8_fp4_paged_sparse_mqa_logits");
  const auto on = [&](const at::Tensor& t) { return t.is_cuda() && t.get_device() == device_index_; };
  require(on(q) && on(q_sf) && on(index_cache) && on(weights) && on(metadata),
          "DeepGEMM sparse MQA logits tensors must be on the DeepGEMM device");
  require(num_max_sparse_blocks > 0 && num_max_sparse_blocks % 4 == 0 && num_max_sparse_blocks <= 4096,
          "sparse MQA logits: block count must be a positive multiple of 4, at most 4096");
  require(sparse_block_kv == 8 || sparse_block_kv == 16, "sparse MQA logits: sparse block must be 8 or 16");
  require(q.scalar_type() == at::kChar && q.dim() == 4 && q.size(1) == 1 && q.size(2) == kSparseHeads &&
              q.size(3) == kIndexRowBytes && q.is_contiguous() && q.size(0) > 0,
          "sparse MQA logits: q must be contiguous packed FP4 int8 [N, 1, 32, 64]");
  const std::int64_t rows = q.size(0);
  require(q_sf.scalar_type() == at::kInt && q_sf.sizes() == at::IntArrayRef({rows, 1, kSparseHeads}) &&
              q_sf.is_contiguous(),
          "sparse MQA logits: q_sf must be contiguous int32 [N, 1, 32]");
  require(index_cache.scalar_type() == at::kByte && index_cache.dim() == 2 && index_cache.stride(1) == 1 &&
              page_kv > 0 && page_kv % sparse_block_kv == 0 && index_cache.size(1) >= page_kv * kIndexSlotBytes &&
              index_cache.stride(0) % 512 == 0 && index_cache.stride(0) <= std::numeric_limits<int>::max(),
          "sparse MQA logits: index cache must be uint8 [pages, page_kv * 68] with a page stride multiple of 512");
  require(weights.scalar_type() == at::kBFloat16 && weights.sizes() == at::IntArrayRef({rows, kSparseHeads}) &&
              weights.stride(1) == 1,
          "sparse MQA logits: weights must be bf16 [N, 32]");
  require(metadata.dim() == 1 && metadata.scalar_type() == at::kByte && metadata.is_contiguous() &&
              metadata.numel() >= 16,
          "sparse MQA logits: metadata must be get_paged_sparse_mqa_logits_metadata's");

  // launch_sm100_sparse_mqa_logits uses a 640-token split with two Q stages,
  // five KV/TMEM stages and one math warpgroup per 128 tokens.
  constexpr std::int64_t q_stages = 2, kv_stages = 5, tmem_stages = 5;
  constexpr std::int64_t math_warpgroups = kSparseSplitKv / 128;
  constexpr std::int64_t threads = (math_warpgroups + 1 + math_warpgroups / 4) * 128;
  const std::int64_t shared = sparse_mqa_logits_smem_fp4(sparse_block_kv, kSparseSplitKv, q_stages,
                                                         kv_stages, tmem_stages);
  require(shared <= kSm100SharedCapacity, "sparse MQA logits exceed SM100 shared memory");
  CompiledKernel compiled;
  {
    std::lock_guard lock(mutex_);
    const std::array<std::int64_t, 2> key{page_kv, sparse_block_kv};
    auto found = fp4_paged_sparse_mqa_logits_kernels_.find(key);
    if (found == fp4_paged_sparse_mqa_logits_kernels_.end()) {
      // kNumHeads is a template argument; shared storage fits 32 heads.
      auto& kernel = compile("deep_gemm/impls/sm100_sparse_mqa_logits.cuh", "sm100_paged_sparse_mqa_logits",
          {std::to_string(kSparseHeads), std::to_string(page_kv), std::to_string(sparse_block_kv), std::to_string(q_stages),
           std::to_string(kv_stages), std::to_string(tmem_stages), std::to_string(math_warpgroups),
           std::to_string(num_sms_), std::to_string(kSparseBlockQ), "true"},
          threads, 1, shared);
      found = fp4_paged_sparse_mqa_logits_kernels_.emplace(key,
          CompiledKernel{&kernel, static_cast<std::uint32_t>(shared)}).first;
    }
    compiled = found->second;
  }

  const std::int64_t width = num_max_sparse_blocks * sparse_block_kv;
  const std::int64_t stride = align_up(width, 1024 / 2);
  auto logits = at::empty({align_up(rows, kSparseBlockQ), stride}, q.options().dtype(at::kBFloat16))
                    .narrow(0, 0, rows).narrow(1, 0, width);
  const auto map_q = fp4_rows_2d(q.data_ptr(), rows * kSparseHeads, q.stride(2), kSparseBlockQ * kSparseHeads);
  const auto map_sf_q = plain_2d(q_sf.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_INT32, 4, kSparseHeads, rows,
                                 kSparseHeads, kSparseBlockQ, q_sf.stride(1));
  const auto map_weights = plain_2d(weights.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, kSparseHeads,
                                    rows, kSparseHeads, kSparseBlockQ, weights.stride(0));
  std::uint32_t stride_u32 = static_cast<std::uint32_t>(stride);
  std::uint32_t page_stride = static_cast<std::uint32_t>(index_cache.stride(0));
  void* out = logits.data_ptr();
  void* cache = index_cache.data_ptr();
  void* meta = metadata.data_ptr();
  compiled.kernel->launch(static_cast<std::uint32_t>(num_sms_), 1, 1,
      {&stride_u32, &page_stride, &out, &cache, &meta,
       const_cast<CUtensorMap*>(&map_q), const_cast<CUtensorMap*>(&map_sf_q),
       const_cast<CUtensorMap*>(&map_weights)},
      current_stream(device_index_), compiled.shared_bytes);
  return logits;
}

}  // namespace qvac_grid
