#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/Functions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc != 3) {
      std::cerr << "usage: " << argv[0]
                << " MANIFEST ARTIFACT_DIRECTORY\n";
      return 2;
    }
    const auto manifest = qvac_grid::KernelManifest::from_file(argv[1]);
    qvac_grid::AotKernelPackage package(manifest, argv[2]);
    package.preflight("DeepseekV4ForCausalLM", "sm90", 4);

    const c10::cuda::CUDAGuard guard(0);
    qvac_grid::FlashMlaAot flashmla(package, 0);
    const auto options =
        at::TensorOptions().device(at::kCUDA, 0).dtype(at::kInt);
    const at::Tensor sequence_lengths = at::tensor({1024}, options);
    const auto metadata = flashmla.decoding_metadata(
        sequence_lengths, 1, 1, std::int64_t{16}, true,
        std::int64_t{512});
    if (metadata.size() != 2 || !metadata[0].is_cuda() ||
        !metadata[1].is_cuda()) {
      throw std::runtime_error("FlashMLA metadata ABI returned invalid outputs");
    }
    const auto status = cudaDeviceSynchronize();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
    std::cout << "component=flash_mla_aot\n"
              << "metadata_outputs=" << metadata.size() << "\n"
              << "scheduler_numel=" << metadata[0].numel() << "\n"
              << "splits_numel=" << metadata[1].numel() << "\n"
              << "python_free=true\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "flash_mla_aot_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
