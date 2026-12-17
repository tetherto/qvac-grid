#include "qvac_grid/layers/linear/package_bf16_gemm.h"

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/model_executor/runtime_options.h"

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

bool aligned(const at::Tensor& tensor) {
  return reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % 16 == 0;
}

}  // namespace

PackageBf16Gemm::PackageBf16Gemm(const AutotuneTable& tuning,
                                 std::map<std::string, TVMFFISafeCallType> functions)
    : tuning_(tuning), functions_(std::move(functions)) {}

std::shared_ptr<PackageBf16Gemm> PackageBf16Gemm::create(const PackageKernels* kernels,
    const AutotuneTable* tuning, const at::Device& device, at::ScalarType dtype) {
  if (tuning == nullptr || !tuning->has_bf16_gemm_modules() || !device.is_cuda() ||
      dtype != at::kBFloat16 || deterministic_inference())
    return {};
  int major = 0, minor = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device.index()));
  // "torch" keeps F.linear for every shape; "cutedsl" has its own dispatcher.
  if (resolve_bf16_gemm_backend(bf16_gemm_backend(), {major, minor, CUDART_VERSION}, false) != "auto")
    return {};
  if (kernels == nullptr)
    throw std::runtime_error("the tuning table records BF16 GEMM modules but the layer has no "
                             "kernel package");
  std::map<std::string, TVMFFISafeCallType> functions;
  for (const auto& row : tuning->bf16_gemm_modules()) {
    if (functions.contains(row.module)) continue;
    if (!kernels->has_module(row.module))
      throw std::runtime_error("the tuning table selects BF16 GEMM module " + row.module +
                               " for M=" + std::to_string(row.m) + " N=" + std::to_string(row.n) +
                               " K=" + std::to_string(row.k) +
                               ", which the kernel package does not ship");
    functions.emplace(row.module, kernels->tvm_function(row.module, "run"));
  }
  return std::shared_ptr<PackageBf16Gemm>(new PackageBf16Gemm(*tuning, std::move(functions)));
}

std::optional<at::Tensor> PackageBf16Gemm::apply(const at::Tensor& x, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias) const {
  if (bias || !x.is_cuda() || x.scalar_type() != at::kBFloat16 ||
      weight.scalar_type() != at::kBFloat16 || x.dim() < 1 || weight.dim() != 2 ||
      x.size(-1) != weight.size(1) || x.requires_grad() || weight.requires_grad())
    return std::nullopt;
  const auto k = weight.size(1), n = weight.size(0);
  if (k == 0 || x.numel() == 0) return std::nullopt;
  const auto m = x.numel() / k;
  const auto* module = tuning_.bf16_gemm_module(m, n, k);
  if (module == nullptr || !x.is_contiguous() || !weight.is_contiguous() || !aligned(x) ||
      !aligned(weight))
    return std::nullopt;
  auto out = at::empty({m, n}, x.options());
  run(*module, x.view({m, k}), weight, out);
  auto shape = x.sizes().vec();
  shape.back() = n;
  return out.view(shape);
}

void PackageBf16Gemm::run(const std::string& module, const at::Tensor& x, const at::Tensor& weight,
                          at::Tensor& out) const {
  const auto found = functions_.find(module);
  TORCH_CHECK(found != functions_.end(), "BF16 GEMM module ", module,
              " is not recorded in the tuning table");
  TORCH_CHECK(x.device() == weight.device() && x.device() == out.device(),
              "BF16 GEMM operands must share a device");
  tvm_ffi_call(found->second, x.device(), x, weight, out);
}

}  // namespace qvac_grid
