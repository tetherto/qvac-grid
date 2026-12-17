// Every BF16 GEMM module a package's tuning table records for this GPU
// ("bf16_gemm_modules", tools/aot/tune_identical_tactics.py) must reproduce
// F.linear (at::linear, cuBLAS's own heuristic) bit for bit for its exact
// (M, N, K): through PackageBf16Gemm::run and ::apply, over several operand
// scales and wide-range operands whose K sums cancel, and inside a captured
// CUDA graph. Without a table for this GPU and
// these libraries, or without such rows, the test skips.
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/linear/package_bf16_gemm.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

// Gaussian values; with `wide` each value scaled by 2^U(-8, 8), so the K sum
// spans many octaves and cancels and a different accumulation order shows in
// the BF16 output instead of rounding away.
at::Tensor operand(std::int64_t rows, std::int64_t columns, bool wide, const at::TensorOptions& fp32) {
  auto values = at::randn({rows, columns}, fp32);
  if (wide) values *= at::exp2(at::randint(-8, 9, {rows, columns}, fp32));
  return values;
}

void require_equal(const at::Tensor& actual, const at::Tensor& expected, const std::string& what) {
  if (at::equal(actual, expected)) return;
  const auto difference = (actual.to(at::kFloat) - expected.to(at::kFloat)).abs();
  throw std::runtime_error(what + ": not bit-identical to F.linear (" +
                           std::to_string(difference.ne(0).sum().item<std::int64_t>()) +
                           " elements differ, max |diff| " +
                           std::to_string(difference.max().item<float>()) + ")");
}

}  // namespace

int main(int argc, char** argv) {
  using namespace qvac_grid;
  try {
    if (argc != 4)
      throw std::invalid_argument("usage: package_bf16_gemm_identity MANIFEST ARTIFACT_DIR DEVICE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    if (c10::cuda::device_count() == 0) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: no CUDA device\n";
      return 77;
    }
    const int device_index = std::stoi(argv[3]);
    const c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    AotKernelPackage package(KernelManifest::from_file(argv[1]), argv[2]);
    const PackageKernels kernels(
        std::shared_ptr<const AotKernelPackage>(&package, [](const auto*) {}), device_index);
    std::unique_ptr<AutotuneTable> table;
    try {
      table = std::make_unique<AutotuneTable>(kernels.data("tuning"), std::vector<int>{device_index});
    } catch (const std::runtime_error& error) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: no tuning table for this GPU (" << error.what() << ")\n";
      return 77;
    }
    const auto gemm = PackageBf16Gemm::create(&kernels, table.get(), device, at::kBFloat16);
    if (!gemm) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: the table records no BF16 GEMM modules for "
                << at::cuda::getCurrentDeviceProperties()->name << '\n';
      return 77;
    }
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const auto fp32 = at::TensorOptions().device(device).dtype(at::kFloat);
    int checked = 0;
    for (const auto& [m, n, k, module] : table->bf16_gemm_modules()) {
      const std::string shape = module + " M=" + std::to_string(m) + " N=" + std::to_string(n) +
                                " K=" + std::to_string(k);
      for (int seed = 0; seed < 12; ++seed) {
        at::manual_seed(seed);
        const double scale = (seed % 4 == 0 ? 0.25 : seed % 4 == 1 ? 1.0 : seed % 4 == 2 ? 4.0 : 16.0);
        const bool wide = seed >= 8;
        const auto x = (operand(m, k, wide, fp32) * scale).to(at::kBFloat16);
        const auto w = (operand(n, k, wide, fp32) * 0.02).to(at::kBFloat16);
        const auto reference = at::linear(x, w);
        auto out = at::empty({m, n}, bf16);
        gemm->run(module, x, w, out);
        require_equal(out, reference, shape + " run seed " + std::to_string(seed));
        const auto applied = gemm->apply(x, w, std::nullopt);
        if (!applied) throw std::runtime_error(shape + ": apply fell back for a recorded shape");
        require_equal(*applied, reference, shape + " apply seed " + std::to_string(seed));
      }
      // Captured once, replayed on new operands written in place.
      auto x = at::randn({m, k}, fp32).to(at::kBFloat16);
      const auto w = (at::randn({n, k}, fp32) * 0.02).to(at::kBFloat16);
      auto out = at::empty({m, n}, bf16);
      at::cuda::CUDAGraph graph;
      {
        const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device_index));
        gemm->run(module, x, w, out);
        graph.capture_begin();
        gemm->run(module, x, w, out);
        graph.capture_end();
      }
      for (int replay = 0; replay < 3; ++replay) {
        x.copy_((at::randn({m, k}, fp32) * (replay + 1)).to(at::kBFloat16));
        graph.replay();
        c10::cuda::device_synchronize();
        require_equal(out, at::linear(x, w), shape + " graph replay " + std::to_string(replay));
      }
      ++checked;
    }
    std::cout << "package BF16 GEMM modules bit-identical to F.linear: " << checked << " shapes\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
