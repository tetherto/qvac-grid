#include "qvac_grid/kernels/table_qk_norm_rope.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace qvac_grid {
void table_qk_norm_rope_(const PackageKernels& kernels, at::Tensor qkv,
    const at::Tensor& positions, const at::Tensor& q_weight,
    const at::Tensor& k_weight, const at::Tensor& table,
    std::int64_t num_q_heads, std::int64_t num_k_heads, std::int64_t head_dim,
    double eps, bool match_cuda, const at::Tensor& axis_map) {
  if (!qkv.is_cuda() || qkv.get_device() != kernels.device_index())
    throw std::invalid_argument("table_qk_norm_rope requires the package's CUDA device");
  for (const auto& t : {positions, q_weight, k_weight, table, axis_map})
    if (t.defined() && t.device() != qkv.device())
      throw std::invalid_argument("table_qk_norm_rope tensors must share a device");
  if (match_cuda) {
    const auto rows = qkv.size(0);
    if ((head_dim != 64 && head_dim != 128 && head_dim != 256) ||
        qkv.dim() != 2 || qkv.stride(1) != 1 ||
        qkv.size(1) != (num_q_heads + 2 * num_k_heads) * head_dim ||
        qkv.scalar_type() != at::kBFloat16 || q_weight.scalar_type() != at::kBFloat16 ||
        k_weight.scalar_type() != at::kBFloat16 || q_weight.dim() != 1 ||
        k_weight.sizes() != q_weight.sizes() || q_weight.size(0) != head_dim ||
        !q_weight.is_contiguous() || !k_weight.is_contiguous() ||
        table.dim() != 2 || table.size(1) != head_dim || !table.is_contiguous() ||
        (table.scalar_type() != at::kFloat && table.scalar_type() != at::kBFloat16) ||
        positions.stride(-1) != 1 ||
        (positions.scalar_type() != at::kInt && positions.scalar_type() != at::kLong) ||
        (axis_map.defined() ? positions.sizes() != at::IntArrayRef({3, rows})
                            : positions.sizes() != at::IntArrayRef({rows})) ||
        (axis_map.defined() && (axis_map.sizes() != at::IntArrayRef({head_dim / 2}) ||
            !axis_map.is_contiguous() || axis_map.scalar_type() != at::kLong)))
      throw std::invalid_argument("table_qk_norm_rope match_cuda tensor layout mismatch");
  }
  if (qkv.size(0) == 0) return;
  const c10::cuda::CUDAGuard guard(qkv.device());
  const auto heads = num_q_heads + num_k_heads;
  const auto heads_per_program = match_cuda && qkv.size(0) * heads > 1024 ? 8 : 1;
  const auto warps = match_cuda && heads_per_program == 1 ? 1 : 4;
  TritonLaunchArgs args;
  args.pointer(qkv).pointer(q_weight).pointer(k_weight).pointer(table).pointer(positions);
  if (axis_map.defined()) args.pointer(axis_map); else args.none();
  args.integer(positions.stride(0)).integer(qkv.stride(0)).integer(num_q_heads * head_dim)
      .constexpr_int(num_q_heads).constexpr_int(heads).constexpr_int(head_dim)
      .constexpr_float(eps).constexpr_bool(match_cuda)
      .constexpr_bool(table.scalar_type() == at::kBFloat16).constexpr_bool(axis_map.defined())
      .constexpr_int(heads_per_program);
  kernels.launch_triton("sglang.kernels.ops.attention.table_qk_norm_rope._table_qk_norm_rope_kernel",
      args, "{'num_warps': " + std::to_string(warps) + ", 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(qkv.size(0)),
       static_cast<std::uint32_t>((heads + heads_per_program - 1) / heads_per_program), 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(qkv.get_device()).stream()));
}
}  // namespace qvac_grid
