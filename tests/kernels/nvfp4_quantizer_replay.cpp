#include "qvac_grid/layers/linear/modelopt_fp4_linear.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& got, const at::Tensor& want, const std::string& name) {
  if (got.sizes() != want.sizes() ||
      !at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
    throw std::runtime_error("NVFP4 linear-scale quantizer mismatch: " + name);
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: nvfp4_quantizer_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".input"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      auto input = get("input"), scale = get("scale");
      FlashinferNvfp4Quantizer quantize(kernels, device, input.size(1), Nvfp4ScaleLayout::Linear);
      auto check = [&](const Nvfp4Activation& output, const std::string& suffix) {
        exact(output.values, get("values" + suffix), prefix + suffix + " packed values");
        exact(output.scales, get("scales" + suffix).view(at::kByte), prefix + suffix + " scales");
      };
      check(quantize(input, scale), "");
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      auto output = quantize(input, scale);
      graph.capture_end();
      input.copy_(get("input2"));
      scale.copy_(get("scale2"));
      graph.replay();
      check(output, "2");
      input.copy_(get("input"));
      scale.copy_(get("scale"));
      graph.replay();
      check(output, "");
    }
    if (!cases) throw std::runtime_error("empty NVFP4 quantizer fixture");
    std::cout << "PASS " << cases << " NVFP4 linear-scale eager/changed-input-and-scale/restore graph cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
