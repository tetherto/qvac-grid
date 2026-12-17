#include "qvac_grid/layers/attention/dsa_indexer_kernels.h"
#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <limits>
#include <cmath>
#include <stdexcept>

namespace qvac_grid {
namespace {
void device(const PackageKernels& kernels, const at::Tensor& t) {
  if (!t.is_cuda() || t.get_device() != kernels.device_index())
    throw std::invalid_argument("DSA indexer input must be on the kernel package's CUDA device");
}
void vector(const at::Tensor& t, const at::Tensor& ref, std::int64_t rows) {
  if (t.device() != ref.device() || t.scalar_type() != at::kInt ||
      t.dim() != 1 || t.numel() != rows || !t.is_contiguous())
    throw std::invalid_argument("DSA top-k metadata must be contiguous CUDA int32 with one entry per score row");
}
auto optional(const at::Tensor& t) {
  return t.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(t))
                     : tvm::ffi::Optional<tvm::ffi::Tensor>();
}
}
at::Tensor dsa_indexer_rotate(const PackageKernels& kernels, const at::Tensor& x) {
  device(kernels, x);
  if (x.dim() < 1 || x.size(-1) < 8 || x.size(-1) > 32768 || (x.size(-1) & (x.size(-1) - 1)) ||
      !x.is_contiguous() || (x.scalar_type() != at::kBFloat16 &&
      x.scalar_type() != at::kHalf && x.scalar_type() != at::kFloat))
    throw std::invalid_argument("DSA query rotation requires contiguous floating input with a power-of-two last dimension >=8");
  const c10::cuda::CUDAGuard guard(x.device());
  const auto dtype = x.scalar_type() == at::kBFloat16 ? "bf16" :
      x.scalar_type() == at::kHalf ? "fp16" : "fp32";
  auto fn = kernels.tvm_function(std::string("hadamard_") + dtype, "hadamard_transform");
  auto input = x.reshape({-1, x.size(-1)}), out = at::empty_like(input);
  if (input.size(0)) tvm_ffi_call(fn, x.device(), input, out, std::pow(x.size(-1), -0.5));
  return out.reshape(x.sizes());
}
std::pair<at::Tensor, at::Tensor> dsa_indexer_act_quant(const PackageKernels& kernels,
    const at::Tensor& x, std::int64_t block, bool round_scale) {
  device(kernels, x);
  if (x.dim() < 1 || !x.is_contiguous() || !x.is_floating_point() ||
      block <= 0 || (block & (block - 1)) || x.size(-1) <= 0 || x.size(-1) % block ||
      x.numel() / x.size(-1) > std::numeric_limits<std::int32_t>::max() ||
      x.size(-1) > std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("DSA activation quantization requires contiguous floating input and a power-of-two block dividing its last dimension");
  const c10::cuda::CUDAGuard guard(x.device());
  auto y = at::empty_like(x, x.options().dtype(at::kFloat8_e4m3fn));
  auto shape = x.sizes().vec(); shape.back() /= block;
  auto scales = at::empty(shape, x.options().dtype(at::kFloat));
  const auto n = x.size(-1), m = x.numel() / n;
  if (m) {
    TritonLaunchArgs args;
    args.pointer(x).pointer(y).pointer(scales).integer(m).integer(n)
        .constexpr_int(block).constexpr_bool(round_scale).constexpr_int(32).constexpr_int(block);
    kernels.launch_triton("sglang.kernels.ops.quantization.act_quant_triton._act_quant_kernel", args,
        round_scale ? "{'num_stages': 0, 'debug': False, 'instrumentation_mode': ''}"
                    : "{'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>((m + 31) / 32), static_cast<std::uint32_t>(n / block), 1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(x.get_device()).stream()));
  }
  return {y, scales};
}

at::Tensor dsa_kpool_topk(const PackageKernels& kernels, TopkV2Ops& v2, const at::Tensor& logits,
    const at::Tensor& lengths, std::int64_t pool, std::int64_t topk, const DsaTopkMapping& m) {
  device(kernels, logits);
  if (logits.scalar_type() != at::kFloat || logits.dim() != 2 || logits.stride(1) != 1 ||
      pool <= 1 || pool > 64 || 64 % pool || topk <= 0 || topk % pool ||
      topk > std::numeric_limits<std::int32_t>::max() - pool ||
      logits.size(0) > std::numeric_limits<std::uint32_t>::max() ||
      logits.size(1) > std::numeric_limits<std::int32_t>::max() ||
      (m.page_table.defined() && m.offsets.defined()) ||
      (m.page_table_row_index.defined() && !m.page_table.defined()) ||
      (m.out_rows != -1 && m.out_rows < logits.size(0)))
    throw std::invalid_argument("DSA pooled top-k requires CUDA FP32 row-major scores, valid pooling/top-k and exclusive page-table/offset mapping");
  const auto rows = logits.size(0);
  vector(lengths, logits, rows);
  auto offsets = m.offsets;
  if (offsets.defined() && offsets.dim() == 2 && offsets.size(1) == 1) offsets = offsets.squeeze(1);
  for (const auto& t : {offsets, m.row_starts, m.seq_lens, m.page_table_row_index})
    if (t.defined()) vector(t, logits, rows);
  if (m.page_table.defined() && (m.page_table.device() != logits.device() ||
      m.page_table.scalar_type() != at::kInt || m.page_table.dim() != 2 ||
      m.page_table.stride(1) != 1 || m.page_table.size(1) <= 0 ||
      (!m.page_table_row_index.defined() && m.page_table.size(0) != rows)))
    throw std::invalid_argument("DSA pooled top-k page table requires CUDA int32 rows with unit column stride");
  const c10::cuda::CUDAGuard guard(logits.device());
  const auto group_topk = topk / pool;
  if (group_topk != 128 && group_topk != 160 && group_topk != 192 &&
      group_topk != 224 && group_topk != 256 && group_topk != 512 && group_topk != 2048)
    throw std::invalid_argument("DSA pooled top-k group count is not supported by the packaged kernels");
  auto result = at::empty({rows, topk + (m.seq_lens.defined() ? pool - 1 : 0)},
      logits.options().dtype(at::kInt));
  // The v2 pooled top-k is enabled by default; dispatch on layout, not model
  // or workload size. Existing AOT wrapper checks device cluster occupancy.
  const bool layout_v2 = logits.stride(0) % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(logits.data_ptr()) % 16 == 0 && !(pool & (pool - 1));
  if (layout_v2) {
    const bool planned = m.topk_v2_plan.defined() && !m.row_starts.defined() &&
        !m.page_table_row_index.defined() && logits.size(1) % 4 == 0;
    if (rows) v2.transform_kpool(logits, lengths, result, pool,
        m.seq_lens, m.page_table, offsets, m.row_starts, m.page_table_row_index,
        planned ? m.topk_v2_plan : at::Tensor());
  } else if (group_topk == 2048) {
    // The unfused path uses sgl-kernel selection, ATen expansion, then a
    // Triton tail append. Do not realign logits to change dispatch.
    if (m.page_table_row_index.defined())
      throw std::invalid_argument("unaligned group_topk=2048 does not support page_table_row_index");
    auto groups = v2.select(logits, lengths, group_topk, m.row_starts).contiguous();
    auto rank = at::arange(group_topk, lengths.options());
    auto valid = rank.unsqueeze(0) < lengths.clamp_max(std::min(logits.size(1), group_topk)).unsqueeze(1);
    auto token_ids = (groups.to(at::kLong).unsqueeze(-1) * pool +
        at::arange(pool, lengths.options().dtype(at::kLong))).reshape({rows, topk});
    valid = valid.unsqueeze(-1).expand({rows, group_topk, pool}).reshape({rows, topk});
    at::Tensor mapped;
    if (m.page_table.defined())
      mapped = m.page_table.gather(1, token_ids.clamp(0, m.page_table.size(1) - 1)).to(at::kInt);
    else if (offsets.defined()) mapped = (token_ids + offsets.to(at::kLong).unsqueeze(1)).to(at::kInt);
    else mapped = token_ids.to(at::kInt);
    auto expanded = at::where(valid, mapped, at::full_like(mapped, -1));
    if (!m.seq_lens.defined()) result = expanded;
    else if (rows) {
      const auto pages = m.page_table.defined() ? m.page_table : expanded;
      const auto tail_offsets = offsets.defined() ? offsets : m.seq_lens;
      std::int64_t block_cols = 1;
      while (block_cols < result.size(1)) block_cols *= 2;
      TritonLaunchArgs args;
      args.pointer(expanded).pointer(m.seq_lens).pointer(lengths).pointer(pages)
          .pointer(tail_offsets).pointer(result).integer(expanded.stride(0)).integer(expanded.stride(1))
          .integer(pages.stride(0)).integer(pages.stride(1)).integer(result.stride(0)).integer(result.stride(1))
          .constexpr_int(topk).constexpr_int(result.size(1)).constexpr_int(m.page_table.defined() ? pages.size(1) : 1)
          .constexpr_int(pool).constexpr_bool(m.page_table.defined()).constexpr_bool(offsets.defined()).constexpr_int(block_cols);
      kernels.launch_triton("sglang.srt.layers.attention.dsa.kpool_fp8_index._append_kpool_tail_to_topk_kernel",
          args, "{'debug': False, 'instrumentation_mode': ''}", {static_cast<std::uint32_t>(rows), 1, 1},
          reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(logits.get_device()).stream()));
    }
  } else {
    const auto operation = "dsa_kpool_topk_" + std::to_string(group_topk);
    auto fn = kernels.tvm_function(operation, "kpool_topk_transform");
    if (rows) tvm_ffi_call(fn, logits.device(), logits, lengths, result, pool,
        optional(m.page_table), optional(offsets), optional(m.row_starts),
        optional(m.seq_lens), optional(m.page_table_row_index));
  }
  if (m.out_rows == -1 || m.out_rows == rows) return result;
  auto padded = at::full({m.out_rows, result.size(1)}, -1, result.options());
  padded.narrow(0, 0, rows).copy_(result);
  return padded;
}

namespace {
// Packages assembled from kernels/specs name a JIT module by its spec id;
// packages recorded from a JIT cache prefix it with sgl_kernel_jit_.
TVMFFISafeCallType jit_function(const PackageKernels& kernels, const std::string& id,
    const char* entrypoint) {
  const auto recorded = "sgl_kernel_jit_" + id;
  return kernels.tvm_function(!kernels.has_module(id) && kernels.has_module(recorded) ? recorded : id,
      entrypoint);
}
std::string bool_arg(bool value) { return value ? "true" : "false"; }
}  // namespace

void dsa_indexer_fused_k_store(const PackageKernels& kernels, const at::Tensor& key,
    const at::Tensor& cache, const at::Tensor& loc, const at::Tensor& weight,
    const at::Tensor& bias, double eps, const at::Tensor& cos_sin, const at::Tensor& positions,
    std::int64_t page_size, bool pdl) {
  device(kernels, key);
  constexpr std::int64_t kHeadDim = 128, kRopeDim = 64;
  if (key.scalar_type() != at::kBFloat16 || key.dim() != 2 || key.size(1) != kHeadDim ||
      key.stride(1) != 1 || page_size <= 0 || (page_size & (page_size - 1)) ||
      cache.device() != key.device() || cache.scalar_type() != at::kByte || cache.dim() != 2 ||
      cache.size(1) != page_size * (kHeadDim + 4) || !cache.is_contiguous() ||
      loc.device() != key.device() || loc.dim() != 1 || loc.numel() != key.size(0) ||
      (loc.scalar_type() != at::kInt && loc.scalar_type() != at::kLong) ||
      weight.device() != key.device() || weight.scalar_type() != at::kFloat ||
      weight.numel() != kHeadDim || bias.device() != key.device() ||
      bias.scalar_type() != at::kFloat || bias.numel() != kHeadDim ||
      cos_sin.device() != key.device() || cos_sin.scalar_type() != at::kFloat ||
      cos_sin.dim() != 2 || cos_sin.size(1) != kRopeDim ||
      positions.device() != key.device() || positions.dim() != 1 ||
      positions.numel() != key.size(0) ||
      (positions.scalar_type() != at::kInt && positions.scalar_type() != at::kLong))
    throw std::invalid_argument("DSA fused index-K store requires BF16 [tokens,128] keys, a uint8 "
        "[pages, page_size*132] cache, per-token locations/positions, FP32 LayerNorm [128] and "
        "FP32 [positions,64] cos/sin");
  if (!key.size(0)) return;
  const c10::cuda::CUDAGuard guard(key.device());
  const auto page = std::to_string(page_size);
  // _jit_k_indexer_norm_rope_store_module: the module takes int64 slots.
  tvm_ffi_call(jit_function(kernels, "dpsk_v32_k_indexer_norm_rope_store_p" + page + "_bf16_t_" +
      bool_arg(pdl) + "_" + page, "forward"), key.device(), key, cache,
      loc.to(at::kLong).contiguous(), weight.reshape({kHeadDim}), bias.reshape({kHeadDim}),
      cos_sin, positions, eps);
}

std::pair<at::Tensor, at::Tensor> dsa_indexer_fused_q(const PackageKernels& kernels,
    const at::Tensor& q, const at::Tensor& weights, double weight_scale,
    const at::Tensor& cos_sin, const at::Tensor& positions, bool pdl) {
  device(kernels, q);
  constexpr std::int64_t kHeadDim = 128, kRopeDim = 64;
  if (q.scalar_type() != at::kBFloat16 || q.dim() != 3 || q.size(2) != kHeadDim ||
      !q.is_contiguous() || weights.device() != q.device() ||
      weights.scalar_type() != at::kBFloat16 || weights.dim() != 2 ||
      weights.size(0) != q.size(0) || weights.size(1) != q.size(1) || weights.stride(1) != 1 ||
      cos_sin.device() != q.device() || cos_sin.scalar_type() != at::kFloat ||
      cos_sin.dim() != 2 || cos_sin.size(1) != kRopeDim ||
      positions.device() != q.device() || positions.dim() != 1 || positions.numel() != q.size(0) ||
      (positions.scalar_type() != at::kInt && positions.scalar_type() != at::kLong))
    throw std::invalid_argument("DSA fused indexer Q requires contiguous BF16 [tokens,heads,128], BF16 "
        "[tokens,heads] head weights, FP32 [positions,64] cos/sin and per-token positions");
  const c10::cuda::CUDAGuard guard(q.device());
  auto q_fp8 = at::empty(q.sizes(), q.options().dtype(at::kFloat8_e4m3fn));
  auto gate = at::empty({q.size(0), q.size(1), 1}, q.options().dtype(at::kFloat));
  if (q.size(0))
    tvm_ffi_call(jit_function(kernels, "dpsk_v4_main_q_indexer_rope_first_quant_bf16_t_" +
        bool_arg(pdl) + "_true_false", "forward"), q.device(), q, q_fp8, weights, gate,
        weight_scale, cos_sin, positions);
  return {q_fp8, gate};
}

std::pair<at::Tensor, at::Tensor> dsa_indexer_gather_keys(const PackageKernels& kernels,
    const at::Tensor& cache, const at::Tensor& pages, const at::Tensor& seq_lens,
    std::int64_t rows, std::int64_t max_seq_len, std::int64_t page_size, std::int64_t head_dim) {
  device(kernels, cache);
  if (cache.scalar_type() != at::kByte || cache.dim() != 2 || !cache.is_contiguous() ||
      cache.size(1) != page_size * (head_dim + 4) || pages.device() != cache.device() ||
      pages.dim() != 2 || pages.scalar_type() != at::kInt || !pages.is_contiguous() ||
      seq_lens.device() != cache.device() || seq_lens.dim() != 1 ||
      seq_lens.numel() != pages.size(0) || !seq_lens.is_contiguous() ||
      rows < 0 || max_seq_len < 0 || head_dim <= 0 || head_dim > 128)
    throw std::invalid_argument("DSA index-K gather requires a uint8 paged index cache, int32 page table and per-request lengths");
  auto key = at::empty({rows, head_dim}, cache.options());
  auto scale = at::empty({rows, 4}, cache.options());
  const auto batch = pages.size(0);
  if (rows && batch && max_seq_len) {
    const c10::cuda::CUDAGuard guard(cache.device());
    std::int64_t batch_pow2 = 1;
    while (batch_pow2 < batch) batch_pow2 *= 2;
    // _get_k_and_s_triton: BLOCK_SIZE 256, BLOCK_SIZE_K 128, one program
    // per (request, 256-token block, 128-wide K slice).
    TritonLaunchArgs args;
    args.pointer(cache).pointer(pages).pointer(key).pointer(scale).pointer(seq_lens)
        .constexpr_int(batch_pow2).constexpr_int(page_size).constexpr_int(cache.size(1))
        .constexpr_int(head_dim).constexpr_int(page_size * head_dim).integer(pages.size(1))
        .constexpr_int(256).constexpr_int(128);
    kernels.launch_triton("sglang.kernels.ops.kvcache.dsa_index_k_cache._get_k_and_s_triton_kernel",
        args, "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(batch), static_cast<std::uint32_t>((max_seq_len + 255) / 256),
         static_cast<std::uint32_t>((head_dim + 127) / 128)},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(cache.get_device()).stream()));
  }
  return {key.view(at::kFloat8_e4m3fn), scale.view(at::kFloat).view({rows})};
}
}  // namespace qvac_grid
