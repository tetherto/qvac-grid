// Mamba state transfers between device and host pools, with prebuilt CUDA
// exports.
#include "qvac_grid/mem_cache/host_pool_transfer.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

namespace qvac_grid {
MambaTransferKernels make_mamba_transfer_kernels(std::shared_ptr<const PackageKernels> kernels) {
  if (!kernels) throw std::invalid_argument("Mamba transfers require a verified kernel package");
  const auto load = kernels->tvm_function("transfer_mamba", "transfer_kv_mamba_pf_lf");
  const auto backup = kernels->tvm_function("transfer_mamba", "transfer_kv_mamba_lf_pf");
  return {
      [kernels, load](const auto& src, const auto& dst, const auto& si, const auto& di,
                      std::int64_t layer, std::int64_t bytes, std::int64_t layout) {
        tvm_ffi_call(load, dst.device(), src, dst, si, di, layer, bytes, layout);
      },
      [kernels, backup](const auto& src, const auto& dst, const auto& si, const auto& di,
                        std::int64_t bytes, std::int64_t layout, std::int64_t layers) {
        tvm_ffi_call(backup, src.device(), src, dst, si, di, bytes, layout, layers);
      }};
}
}  // namespace qvac_grid
