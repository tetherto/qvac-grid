#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::runtime_error(
          "usage: deepseek_moe_align_smoke MANIFEST ARTIFACT_DIR DEVICE TOKENS");
    if (!std::getenv("CUDA_DISABLE_PTX_JIT") ||
        std::string(std::getenv("CUDA_DISABLE_PTX_JIT")) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    constexpr std::int64_t experts = 256;
    constexpr std::int64_t topk = 6;
    constexpr std::int64_t block_size = 8;
    const int device = std::stoi(argv[3]);
    const std::int64_t tokens = std::stoll(argv[4]);
    if (tokens <= 0) throw std::runtime_error("TOKENS must be positive");
    c10::cuda::CUDAGuard guard(device);
    qvac_grid::AotKernelPackage package(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    package.preflight("DeepseekV4ForCausalLM", qvac_grid::AotKernelPackage::device_target(device), 4);
    // The shared Marlin launchers (fused_marlin_moe's inactive-prefix alignment).
    const qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}), device);
    const auto ops = qvac_grid::make_marlin_moe_kernels(kernels);
    const auto options = at::TensorOptions().device(at::kCUDA, device);
    at::Tensor ids = at::remainder(
        at::arange(tokens * topk, options.dtype(at::kInt)), experts)
                         .view({tokens, topk})
                         .contiguous();
    const std::int64_t numel = ids.numel();
    const std::int64_t capacity =
        numel < experts + 1 ? numel * block_size
                            : numel + (experts + 1) * (block_size - 1);
    at::Tensor sorted = at::empty({capacity}, options.dtype(at::kInt));
    at::Tensor expert_ids = at::empty(
        {(capacity + block_size - 1) / block_size}, options.dtype(at::kInt));
    at::Tensor count = at::empty({2}, options.dtype(at::kInt));
    at::Tensor cumsum = at::empty({experts + 2}, options.dtype(at::kInt));
    if (cudaDeviceSynchronize() != cudaSuccess)
      throw std::runtime_error("pre-alignment CUDA synchronization failed");
    const auto begin = std::chrono::steady_clock::now();
    ops.moe_align_block_size(ids, experts + 1, block_size, sorted,
                             expert_ids, count, cumsum, true, false, true);
    const cudaError_t status = cudaDeviceSynchronize();
    const auto end = std::chrono::steady_clock::now();
    if (status != cudaSuccess)
      throw std::runtime_error(std::string("alignment CUDA failure: ") +
                               cudaGetErrorString(status));
    const std::int32_t used = count[0].item<std::int32_t>();
    if (used < numel || used > capacity || used % block_size != 0)
      throw std::runtime_error("invalid aligned token count");
    const double milliseconds =
        std::chrono::duration<double, std::milli>(end - begin).count();
    std::cout << "deepseek_moe_align_smoke: PASS tokens=" << tokens
              << " assignments=" << numel << " aligned=" << used
              << " milliseconds=" << milliseconds << '\n';
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_moe_align_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
