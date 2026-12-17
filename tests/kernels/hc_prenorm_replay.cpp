#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
using namespace qvac_grid;
namespace {
void exact(const at::Tensor& got, const at::Tensor& want, const std::string& name) {
  if (got.sizes() != want.sizes() || got.scalar_type() != want.scalar_type() ||
      !at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
    throw std::runtime_error("HC prenorm mismatch: " + name);
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: hc_prenorm_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    DeepGemmAot gemm(kernels);
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".residual"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      const auto splits = fixture.load(prefix + "splits", at::kCPU).item<std::int64_t>();
      auto input = get("residual"), weight = get("weight");
      const auto forward = [&] { return gemm.hc_prenorm(input, weight, splits); };
      const auto check = [&](const auto& output, const std::string& suffix) {
        exact(output.dot, get("dot" + suffix), prefix + "dot" + suffix);
        exact(output.square_sum, get("square" + suffix), prefix + "square" + suffix);
      };
      check(forward(), "");
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); auto output = forward(); graph.capture_end();
      for (const auto& suffix : {std::string("2"), std::string("")}) {
        input.copy_(get("residual" + suffix)); graph.replay(); check(output, suffix);
      }
      std::cout << "PASS " << prefix << "eager/changed/restored graph\n" << std::flush;
    }
    if (!cases) throw std::runtime_error("empty HC prenorm fixture");
    std::cout << "PASS " << cases << " actual-checkpoint HC prenorm cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
