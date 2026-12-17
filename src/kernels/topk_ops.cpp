#include "qvac_grid/kernels/topk_ops.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <algorithm>
#include <tuple>

namespace qvac_grid {
namespace {
const KernelArtifactRecord& unique_artifact(const AotKernelPackage& package,
    const char* operation, const char* abi_kind) {
  const KernelArtifactRecord* match = nullptr;
  for (const auto& artifact : package.manifest().artifacts()) {
    if (!same_sgl_kernel_jit_module(artifact.operation, operation) || artifact.abi_kind != abi_kind) continue;
    if (match) throw std::runtime_error(std::string("ambiguous AOT operation: ") + operation);
    match = &artifact;
  }
  if (!match) throw std::runtime_error(std::string("missing AOT operation: ") + operation);
  return *match;
}
}  // namespace
std::unique_ptr<AotLibrary> load_topk_v2_module(const AotKernelPackage& package, int device_index) {
  // The top-k v2 module has the persistent-cluster limits compiled in
  // (-DSGL_TOPK_V2_MAX_C8_OCC2 / _C16_OCC1), from the device's
  // cudaOccupancyMaxActiveClusters, 0 when no cluster of that shape is
  // schedulable. The packaged module was built for the values its record
  // names; a device that reports others is rejected.
  const auto& artifact =
      unique_artifact(package, "sgl_kernel_jit_dpsk_v4_topk_v2_true", "tvm_ffi_safe_call");
  const auto& probe_artifact =
      unique_artifact(package, "sgl_kernel_jit_occupancy_cluster_probe", "tvm_ffi_safe_call");
  const std::unique_ptr<AotLibrary> probe = package.load_tvm_ffi(probe_artifact);
  const auto probe_fn = reinterpret_cast<TVMFFISafeCallType>(
      probe->symbol("__tvm_ffi_get_max_active_clusters"));
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_index));
  for (const auto& [selector, cluster_size, occupancy] :
       {std::tuple{"max_active_clusters_c8_occ2", 8, 2},
        std::tuple{"max_active_clusters_c16_occ1", 16, 1}}) {
    const auto recorded = artifact.selectors.find(selector);
    if (recorded == artifact.selectors.end())
      throw std::runtime_error("kernel package record " + artifact.file +
                               " does not name the selector " + selector +
                               " its -DSGL_TOPK_V2_MAX_* build flag was derived from");
    const tvm::ffi::Any clusters = tvm::ffi::Function::InvokeExternC(
        nullptr, probe_fn, static_cast<std::int64_t>(cluster_size),
        static_cast<std::int64_t>(occupancy));
    const std::int64_t device_value = clusters.cast<std::int64_t>();
    if (std::to_string(device_value) != recorded->second)
      throw std::runtime_error(
          std::string("top-k v2 module ") + artifact.file + " was built for " + selector +
          "=" + recorded->second + ", but device " + std::to_string(device_index) +
          " reports " + std::to_string(device_value) +
          " (cudaOccupancyMaxActiveClusters); no packaged module covers this device");
  }
  return package.load_tvm_ffi(artifact);
}

at::Tensor TopkV2Ops::plan(const at::Tensor& lengths, at::Tensor output) {
  if (!lengths.is_cuda() || lengths.get_device() != device_index_ ||
      lengths.scalar_type() != at::kInt || lengths.dim() != 1 || !lengths.is_contiguous())
    throw std::invalid_argument("top-k plan requires contiguous CUDA int32 lengths on the AOT device");
  if (!output.defined()) output = at::empty({lengths.size(0) + 1, 2}, lengths.options());
  if (output.device() != lengths.device() || output.scalar_type() != at::kInt ||
      output.sizes() != at::IntArrayRef({lengths.size(0) + 1, 2}) || !output.is_contiguous())
    throw std::invalid_argument("top-k plan output must be contiguous int32 [rows+1,2] on the length device");
  if (!library_) library_ = load_topk_v2_module(package_, device_index_);
  tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(library_->symbol("__tvm_ffi_topk_plan")),
      lengths.device(), lengths, output, std::int32_t{-1});
  return output;
}

void TopkV2Ops::load_common_ops() {
  if (common_ops_) return;
  const KernelArtifactRecord* record = nullptr;
  for (const auto& a : package_.manifest().artifacts()) {
    if (a.abi_kind != "c10_dispatcher" ||
        std::find(a.entrypoints.begin(), a.entrypoints.end(), "sgl_kernel::fast_topk") == a.entrypoints.end()) continue;
    if (record) throw std::runtime_error("ambiguous packaged sgl_kernel::fast_topk operator");
    record = &a;
  }
  if (!record) throw std::runtime_error("package is missing sgl_kernel::fast_topk / fast_topk_transform_fused");
  common_ops_ = package_.load_c10_dispatcher(*record);
}

at::Tensor TopkV2Ops::select(const at::Tensor& scores, const at::Tensor& lengths,
    std::int64_t topk, const at::Tensor& starts) {
  if (!scores.is_cuda() || scores.get_device() != device_index_ || topk != 2048)
    throw std::invalid_argument("sgl-kernel fast_topk requires its package device and topk=2048");
  const c10::cuda::CUDAGuard guard(scores.device());
  load_common_ops();
  auto out = at::empty({scores.size(0), topk}, scores.options().dtype(at::kInt));
  std::vector<c10::IValue> stack{scores, out, lengths,
      starts.defined() ? c10::IValue(starts) : c10::IValue()};
  c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::fast_topk", "").callBoxed(&stack);
  return out;
}

at::Tensor TopkV2Ops::transform_paged(const at::Tensor& scores, const at::Tensor& lengths,
    const at::Tensor& pages, const at::Tensor& cu_q, std::int64_t topk, const at::Tensor& starts) {
  if (!scores.is_cuda() || scores.get_device() != device_index_ || topk != 2048)
    throw std::invalid_argument("sgl-kernel PAGED transform requires its package device and topk=2048");
  const c10::cuda::CUDAGuard guard(scores.device());
  load_common_ops();
  auto out = at::empty({scores.size(0), topk}, scores.options().dtype(at::kInt));
  std::vector<c10::IValue> stack{scores, lengths, out, pages, cu_q,
      starts.defined() ? c10::IValue(starts) : c10::IValue()};
  c10::Dispatcher::singleton().findSchemaOrThrow("sgl_kernel::fast_topk_transform_fused", "").callBoxed(&stack);
  return out;
}

at::Tensor TopkV2Ops::transform_paged_v2(const at::Tensor& scores, const at::Tensor& lengths,
    const at::Tensor& pages, std::int64_t page_size, const at::Tensor& plan, std::int64_t topk) {
  const auto rows = scores.size(0);
  if (!scores.is_cuda() || scores.get_device() != device_index_ || scores.dim() != 2 ||
      scores.scalar_type() != at::kFloat || scores.stride(1) != 1 || scores.stride(0) % 4 ||
      topk <= 0 || topk > 2048 || page_size <= 0 ||
      lengths.device() != scores.device() || lengths.scalar_type() != at::kInt ||
      lengths.dim() != 1 || lengths.numel() != rows || !lengths.is_contiguous() ||
      pages.device() != scores.device() || pages.scalar_type() != at::kInt || pages.dim() != 2 ||
      pages.size(0) != rows || pages.stride(1) != 1 ||
      plan.device() != scores.device() || plan.scalar_type() != at::kInt ||
      plan.sizes() != at::IntArrayRef({rows + 1, 2}) || !plan.is_contiguous())
    throw std::invalid_argument("paged top-k v2 requires FP32 [rows, width] scores (row stride %4), "
        "int32 lengths, [rows, pages] int32 page table, 0 < topk <= 2048 and the per-forward plan");
  if (!library_) library_ = load_topk_v2_module(package_, device_index_);
  auto out = at::empty({rows, topk}, lengths.options());
  if (rows)
    tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(library_->symbol("__tvm_ffi_topk_transform_paged")),
        scores.device(), scores, lengths, pages, out, static_cast<std::uint32_t>(page_size), plan, nullptr);
  return out;
}

void TopkV2Ops::transform_kpool(const at::Tensor& scores,
    const at::Tensor& lengths, at::Tensor out, std::int64_t pool_size,
    const at::Tensor& token_seq_lens, const at::Tensor& page_table,
    const at::Tensor& offsets, const at::Tensor& row_starts,
    const at::Tensor& page_table_row_index, const at::Tensor& plan) {
  if (!scores.is_cuda() || scores.get_device() != device_index_)
    throw std::invalid_argument("DSA top-k v2 scores must match the AOT device");
  if (!library_) library_ = load_topk_v2_module(package_, device_index_);
  const auto optional = [](const at::Tensor& t) {
    return t.defined() ? tvm::ffi::Optional<tvm::ffi::Tensor>(tvm_bridge::owning_tensor(t))
                       : tvm::ffi::Optional<tvm::ffi::Tensor>();
  };
  const auto fn = [&](const char* symbol) {
    return reinterpret_cast<TVMFFISafeCallType>(library_->symbol(symbol));
  };
  if (plan.defined()) {
    tvm_ffi_call(fn("__tvm_ffi_topk_transform_kpool"), scores.device(), scores,
        lengths, optional(token_seq_lens), optional(page_table), optional(offsets),
        out, std::int64_t{1}, pool_size, plan);
  } else {
    tvm_ffi_call(fn("__tvm_ffi_topk_transform_kpool_ragged"), scores.device(), scores,
        lengths, optional(row_starts), optional(token_seq_lens), optional(page_table),
        optional(page_table_row_index), optional(offsets), out, std::int64_t{1}, pool_size);
  }
}

}  // namespace qvac_grid
