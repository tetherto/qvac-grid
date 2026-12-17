#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/layers/quantization/nvfp4_marlin.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/model_loader/model_weights.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: marlin_replay MANIFEST FIXTURE_DIR DEVICE");
    const int index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(index);
    const at::Device device(at::kCUDA, index);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, index);
    TorchCheckpoint fixture(argv[2]);
    int count = 0;
    for (; fixture.contains("case" + std::to_string(count) + ".weight"); ++count) {
      const auto prefix = "case" + std::to_string(count) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      auto global = get("global");
      auto raw_weight = get("weight");
      ModelOptFp4Config quant(true, {}, 16, {}, {});
      quant.set_linear_backend("marlin");
      ReplicatedLinear layer(raw_weight.size(1) * 2, raw_weight.size(0),
          LinearOptions{.bias = false, .params_dtype = global.scalar_type(),
              .quant_config = &quant, .device = device, .kernels = &kernels});
      ModelWeights registry;
      registry.add(layer, "linear");
      std::set<std::string> loaded;
      for (const auto& [name, value] : std::vector<std::pair<std::string, at::Tensor>>{
          {"weight", raw_weight}, {"weight_scale", get("scales")}, {"weight_scale_2", global}}) {
        auto& p = layer.param(name);
        p.weight_loader(p, value, {});
        registry.note_loaded("linear." + name, {});
        loaded.insert("linear." + name);
      }
      registry.finish(loaded);
      const auto& result = dynamic_cast<const ModelOptFp4MarlinLinearMethod&>(layer.quant_method()).marlin_weights();
      for (const auto& [name, value] : std::vector<std::pair<std::string, at::Tensor>>{
          {"weight", result.weight}, {"scales", result.scales},
          {"global", result.global_scale}, {"workspace", result.workspace}}) {
        const auto expected = get("expected_" + name);
        if (expected.scalar_type() != value.scalar_type() || expected.sizes() != value.sizes() ||
            !at::equal(expected.contiguous().view(at::kByte), value.contiguous().view(at::kByte)))
          throw std::runtime_error("Marlin mismatch: " + prefix + name);
      }

    }
    if (!count) throw std::runtime_error("empty Marlin fixture");
    std::cout << "PASS " << count << " exact Marlin repacks/scales/global/workspace\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
