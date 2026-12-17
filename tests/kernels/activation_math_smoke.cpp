// BF16 SiLU boundary of the activation kernel on SM90: activations are
// compiled with --use_fast_math on SM90. A precise-math package returns
// adjacent BF16 values and must fail.
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, 0) != cudaSuccess)
      throw std::runtime_error("cannot query CUDA device");
    if (properties.major != 9) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: recorded arithmetic fixture requires SM90\n";
      return 0;
    }
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    const auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
    auto gate = at::full({1, 8}, 0.0004444122314453125, options);
    auto up = at::tensor(
        {-0.12255859375f, 0.0306396484375f, 0.2451171875f, 0.01531982421875f,
         0.061279296875f, -0.0306396484375f, 0.0f, 0.0306396484375f},
        at::TensorOptions().dtype(at::kFloat)).reshape({1, 8}).to(options);
    auto expected = at::tensor(
        {-2.7298927307128906e-5f, 6.8247318267822266e-6f, 5.459785461425781e-5f,
         3.4123659133911133e-6f, 1.3649463653564453e-5f, -6.8247318267822266e-6f,
         0.0f, 6.8247318267822266e-6f},
        at::TensorOptions().dtype(at::kFloat)).reshape({1, 8}).to(options);
    auto input = at::cat({gate, up}, -1);
    auto output = at::empty_like(up);
    qvac_grid::tvm_ffi_call(
        kernels.tvm_function("activation_bf16_t_true", "run_activation"),
        device, input, output, std::string("silu"));
    if (!at::equal(output, expected))
      throw std::runtime_error("packaged activation does not match upstream SM90 fast-math rounding");
    std::cout << "component=activation_math status=pass exact=8/8\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
