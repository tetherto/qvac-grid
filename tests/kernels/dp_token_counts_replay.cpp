#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <filesystem>
#include <iostream>

int main() {
  using namespace qvac_grid;
  const char* root = std::getenv("QVAC_GRID_TEST_DP_PACKAGE");
  if (!root || !std::filesystem::is_regular_file(std::filesystem::path(root) / "manifest.json")) {
    std::cout << "SKIP: QVAC_GRID_TEST_DP_PACKAGE is unavailable\n"; return 77;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
    std::cout << "SKIP: no CUDA device\n"; return 77;
  }
  try {
    const c10::cuda::CUDAGuard device_guard(0);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(std::filesystem::path(root) / "manifest.json"), root);
    PackageKernels kernels(package, 0);
    const auto stream = c10::cuda::getStreamFromPool();
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    for (int width : {1, 2, 3, 4, 8, 16}) {
      auto output = at::empty({width}, at::TensorOptions().device(at::kCUDA).dtype(at::kLong));
      for (std::int64_t base : {0LL, 1LL, 17LL, 134217728LL, 4294967296LL}) {
        std::vector<std::int64_t> values;
        for (int i = 0; i < width; ++i) values.push_back(base + i);
        const auto expected = at::tensor(values, at::kLong);
        write_dp_token_counts(output, values, &kernels);  // compile/load before capture
        if (!at::equal(output.cpu(), expected)) throw std::runtime_error("eager DP count mismatch");
        at::cuda::CUDAGraph graph;
        graph.capture_begin();
        write_dp_token_counts(output, values, &kernels);
        graph.capture_end();
        for (int replay = 0; replay < 3; ++replay) {
          output.fill_(-1);
          graph.replay();
          if (!at::equal(output.cpu(), expected)) throw std::runtime_error("graph DP count mismatch");
        }
      }
    }
    std::cout << "T write_host_ints: 30 eager cases, 90 graph replays exact\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
