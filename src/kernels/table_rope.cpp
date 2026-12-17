#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

namespace qvac_grid {
void table_rope_inplace(const PackageKernels& kernels, at::Tensor q, at::Tensor k,
    const at::Tensor& table, const at::Tensor& positions, bool neox) {
  if (!q.is_cuda() || q.get_device() != kernels.device_index() || q.dim() != 3 || k.dim() != 3 ||
      k.device() != q.device() || q.size(0) != k.size(0) || q.size(2) != k.size(2) ||
      q.stride(2) != 1 || k.stride(2) != 1 || table.dim() != 2 || table.device() != q.device() ||
      table.scalar_type() != at::kFloat || table.size(1) != q.size(2) || !table.is_contiguous() ||
      positions.device() != q.device() || positions.dim() != 1 || positions.numel() != q.size(0) ||
      !positions.is_contiguous() || (positions.scalar_type() != at::kInt && positions.scalar_type() != at::kLong))
    throw std::invalid_argument("table RoPE requires matching CUDA Q/K rotary views, FP32 table and contiguous token positions");
  const KernelArtifactRecord* selected = nullptr;
  for (const auto& record : kernels.manifest().artifacts()) {
    const auto matches = [&](const char* key, const std::string& value) {
      const auto it = record.selectors.find(key); return it != record.selectors.end() && it->second == value;
    };
    if (record.abi_kind == "tvm_ffi_safe_call" && matches("operation", "table_rope_inplace") &&
        matches("rotary_dim", std::to_string(table.size(1))) && matches("is_neox", neox ? "true" : "false") &&
        matches("dtype", c10::toString(k.scalar_type())) && matches("q_dtype", c10::toString(q.scalar_type()))) {
      if (selected) throw std::runtime_error("ambiguous table RoPE package specialization");
      selected = &record;
    }
  }
  if (!selected) throw std::runtime_error("no packaged table RoPE for rotary_dim=" + std::to_string(table.size(1)) +
      " key=" + c10::toString(k.scalar_type()) + " query=" + c10::toString(q.scalar_type()) +
      " is_neox=" + (neox ? "true" : "false"));
  const auto function = kernels.tvm_function(selected->operation, "run_rope");
  if (!q.size(0)) return;
  tvm_ffi_call(function, q.device(), q, k, table, positions);
}
}  // namespace qvac_grid
