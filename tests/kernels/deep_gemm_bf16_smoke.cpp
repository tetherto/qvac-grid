#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <memory>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

// The packaged DeepGEMM sm90_bf16_gemm cubins --enable-deterministic-inference
// runs its BF16 linears on: results match
// a float reference, and every row is bit-identical whatever M it is
// computed with (batch invariance) and however N is split.
namespace {

void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::runtime_error("usage: deep_gemm_bf16_smoke MANIFEST DEVICE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    require(ptx_jit != nullptr && std::string(ptx_jit) == "1",
            "CUDA_DISABLE_PTX_JIT=1 is required");
    const std::filesystem::path manifest(argv[1]);
    const int device = std::stoi(argv[2]);
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(manifest),
                                        manifest.parent_path());
    package.manifest().validate_production_abi();
    // DeepGEMM kernels are compiled by the PackageKernels sidecar.
    qvac_grid::PackageKernels deep_gemm_kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    qvac_grid::DeepGemmAot& deep_gemm = deep_gemm_kernels.deep_gemm();

    at::manual_seed(23);
    const auto options = at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16);
    constexpr std::int64_t kRows = 4096;
    for (const auto [n, k] : {std::pair<std::int64_t, std::int64_t>{6656, 2560},
                              {2560, 320},
                              {512, 2560},
                              {48, 2560},
                              {124160, 2560}}) {
      const at::Tensor a = at::randn({kRows, k}, options);
      const at::Tensor b = at::randn({n, k}, options) / 32.0;
      const at::Tensor full = deep_gemm.bf16_gemm(a, b);
      const at::Tensor reference =
          at::matmul(a.narrow(0, 0, 64).to(at::kFloat), b.to(at::kFloat).t());
      require(at::allclose(full.narrow(0, 0, 64).to(at::kFloat), reference, 0.02, 0.05),
              "DeepGEMM BF16 GEMM differs from the float reference (n=" + std::to_string(n) +
                  ")");
      for (const std::int64_t m : {1, 3, 8, 16, 17, 33, 100, 129, 1000}) {
        require(at::equal(deep_gemm.bf16_gemm(a.narrow(0, 0, m).contiguous(), b),
                          full.narrow(0, 0, m)),
                "DeepGEMM BF16 GEMM is not batch invariant (n=" + std::to_string(n) +
                    ", m=" + std::to_string(m) + ")");
      }
      if (n >= 64) {
        const std::int64_t half = n / 2 / 16 * 16;
        require(at::equal(deep_gemm.bf16_gemm(a.narrow(0, 0, 8).contiguous(),
                                              b.narrow(0, 0, half).contiguous()),
                          full.narrow(0, 0, 8).narrow(1, 0, half)),
                "DeepGEMM BF16 GEMM depends on how N is split (n=" + std::to_string(n) + ")");
      }
    }
    std::cout << "deep_gemm_bf16_batch_invariant=true\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
