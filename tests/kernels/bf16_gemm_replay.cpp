#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/model_executor/runtime_options.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& got, const at::Tensor& want, const std::string& name) {
  if (got.sizes() != want.sizes() || got.scalar_type() != want.scalar_type() ||
      !at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
    throw std::runtime_error("BF16 GEMM mismatch: " + name);
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: bf16_gemm_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (int shape = 0; fixture.contains("shape" + std::to_string(shape) + ".weight"); ++shape) {
      const auto prefix = "shape" + std::to_string(shape) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      const auto weight = get("weight");
      for (const auto backend : {"auto", "cutedsl", "torch"}) {
        set_bf16_gemm_backend(backend);
        for (const bool bias : {false, true}) {
          ReplicatedLinear layer(weight.size(1), weight.size(0),
              LinearOptions{.bias=bias, .device=device, .kernels=&kernels});
          layer.param("weight").data.copy_(weight);
          if (bias) layer.param("bias").data.copy_(get("bias"));
          MergedColumnParallelRepeatedLinear repeated(weight.size(1),
              {weight.size(0) * 2}, {}, LinearOptions{.bias=false, .device=device,
                  .tp_group={0,2}, .kernels=&kernels});
          if (repeated.kernels() != &kernels)
            throw std::runtime_error("repeated linear lost its package binding");
          repeated.param("weight").data.copy_(weight);
          for (int row = 0; fixture.contains(prefix + "row" + std::to_string(row) + ".input"); ++row) {
            const auto key = "row" + std::to_string(row) + ".";
            auto x = get(key + "input");
            const auto result = key + "bias" + std::to_string(bias) + "." +
                (std::string_view(backend) == "torch" ? "torch_" : "");
            const auto context = prefix + backend + "." + result;
            exact(layer.forward(x), get(result + "output"), context + "eager");
            if (!bias) exact(repeated.forward(x), get(result + "output"), context + "repeated eager");
            if (x.size(0)) {
              at::cuda::CUDAGraph graph;
              graph.capture_begin();
              auto output = layer.forward(x);
              auto repeated_output = bias ? at::Tensor() : repeated.forward(x);
              graph.capture_end();
              x.copy_(get(key + "input2")); graph.replay();
              exact(output, get(result + "output2"), context + "changed graph");
              if (!bias) exact(repeated_output, get(result + "output2"), context + "repeated changed graph");
              x.copy_(get(key + "input")); graph.replay();
              exact(output, get(result + "output"), context + "restored graph");
              if (!bias) exact(repeated_output, get(result + "output"), context + "repeated restored graph");
            }
            ++cases;
          }
        }
      }
    }
    if (!cases) throw std::runtime_error("empty BF16 GEMM fixture");
    std::cout << "PASS " << cases << " BF16 GEMM eager/graph cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
