#include "qvac_grid/layers/moe/topk_triton.h"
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
    const auto path = std::filesystem::path(argv[2]);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(path / "manifest.json"), path);
    PackageKernels kernels(package, 0);
    TorchCheckpoint fixture(argv[1]);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
    int checks = 0;
    for (const auto [experts, topk] : {std::pair{64, 6}, std::pair{128, 3},
                                      std::pair{256, 6}, std::pair{384, 6}})
      for (int rows : {1, 7, 33})
        for (bool log1p : {false, true})
          for (bool bf16 : {false, true})
            for (int token_bias : {0, 1, 2}) {
              const auto key = std::to_string(experts) + "." + std::to_string(rows) + "." +
                  std::to_string(log1p) + "." + std::to_string(bf16) + "." + std::to_string(token_bias);
              auto logits = fixture.view(key + ".0.logits").cuda();
              auto bias = fixture.view(key + ".bias").cuda();
              auto alt = token_bias ? fixture.view(key + ".alt").cuda() : at::Tensor{};
              auto input = token_bias ? fixture.view(key + ".0.input").cuda() : at::Tensor{};
              auto invoke = [&] {
                return sqrtsoftplus_topk(kernels, logits, bias, topk, 1.5, log1p, alt, input,
                    token_bias ? std::optional<int64_t>(42) : std::nullopt, token_bias ? 1e-20 : 0.0);
              };
              auto check = [&](const auto& result, int iteration) {
                const auto prefix = key + "." + std::to_string(iteration);
                if (!at::equal(result.first.cpu().contiguous().view(at::kByte),
                               fixture.view(prefix + ".weights").contiguous().view(at::kByte)) ||
                    !at::equal(result.second.cpu(), fixture.view(prefix + ".ids")))
                  throw std::runtime_error("sqrtsoftplus router differs from upstream: " + prefix);
                ++checks;
              };
              check(invoke(), 0);
              at::cuda::CUDAGraph graph;
              graph.capture_begin();
              auto out = invoke();
              graph.capture_end();
              for (int iteration = 1; iteration < 3; ++iteration) {
                const auto prefix = key + "." + std::to_string(iteration);
                logits.copy_(fixture.view(prefix + ".logits").cuda());
                if (token_bias) input.copy_(fixture.view(prefix + ".input").cuda());
                graph.replay();
                check(out, iteration);
              }
            }
    std::cout << checks << " byte-exact sqrtsoftplus eager/graph comparisons\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
