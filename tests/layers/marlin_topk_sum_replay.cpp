#include "qvac_grid/layers/moe/marlin_runner.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  if (argc != 3) return 77;
  try {
    c10::cuda::CUDAGuard device(0);
    TorchCheckpoint fixture(argv[1]);
    const auto path = std::filesystem::path(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(path / "manifest.json"), path);
    PackageKernels kernels(package, 0);
    const auto ops = make_marlin_moe_kernels(kernels);
    if (!ops.topk_sum) throw std::runtime_error("package has no Marlin top-k sum");
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
    int checks = 0;
    for (int row = 0; row < 4; ++row) {
      const auto prefix = std::to_string(row) + ".";
      auto x = fixture.view(prefix + "0.x").cuda();
      auto check = [&](const at::Tensor& out, int iteration) {
        const auto expected = fixture.view(prefix + std::to_string(iteration) + ".expected");
        if (!at::equal(out.cpu().contiguous().view(at::kByte), expected.contiguous().view(at::kByte)))
          throw std::runtime_error("Marlin top-k sum differs from upstream: " + prefix);
        ++checks;
      };
      check(ops.topk_sum(x), 0);
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      auto out = ops.topk_sum(x);
      graph.capture_end();
      for (int iteration = 1; iteration < 3; ++iteration) {
        x.copy_(fixture.view(prefix + std::to_string(iteration) + ".x").cuda());
        graph.replay();
        check(out, iteration);
      }
    }
    std::cout << checks << " exact Marlin top-k sum eager/graph comparisons\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
