#include "qvac_grid/layers/linear/modelopt_fp4_linear.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/model_loader/model_weights.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
#include <set>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& got, const at::Tensor& want, const std::string& name) {
  if (got.sizes() != want.sizes() || got.scalar_type() != want.scalar_type() ||
      !at::equal(got.contiguous().view(at::kByte), want.contiguous().view(at::kByte)))
    throw std::runtime_error("NVFP4 CuTe mismatch: " + name);
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 5) throw std::invalid_argument(
        "usage: nvfp4_cute_linear_replay MANIFEST DEVICE FIXTURE [--package-tuning]");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    const bool package_tuning = argc == 5 && std::string(argv[4]) == "--package-tuning";
    if (argc == 5 && !package_tuning) throw std::invalid_argument("unknown replay option");
    AutotuneTable tuning(package_tuning ? kernels.data("tuning") :
        json::Value(json::Value::Object{}));
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (int shape = 0; fixture.contains("shape" + std::to_string(shape) + ".weight"); ++shape) {
      const auto prefix = "shape" + std::to_string(shape) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      const auto raw = get("weight");
      ModelOptFp4Config quant(true, {}, 16, {}, {});
      quant.set_linear_backend("flashinfer_cutedsl");
      MergedColumnParallelLinear layer(raw.size(1) * 2, {raw.size(0) / 2, raw.size(0) / 2},
          LinearOptions{.bias = false, .params_dtype = at::kBFloat16, .quant_config = &quant,
              .device = device, .kernels = &kernels, .tuning = &tuning});
      ModelWeights weights;
      weights.add(layer, "linear");
      std::set<std::string> loaded;
      for (const auto* name : {"weight", "weight_scale", "weight_scale_2", "input_scale"}) {
        auto& p = layer.param(name);
        const auto source = get(name);
        for (std::int64_t shard = 0; shard < 2; ++shard) {
          const auto value = source.dim() == 1 ? source.narrow(0, shard, 1) :
              source.narrow(0, shard * raw.size(0) / 2, raw.size(0) / 2);
          p.weight_loader(p, value, shard);
          weights.note_loaded(std::string("linear.") + name, shard);
        }
        loaded.insert(std::string("linear.") + name);
      }
      const auto loaded_scales = layer.param("weight_scale").data;
      weights.finish(loaded);
      const auto& linear = dynamic_cast<const ModelOptFp4LinearMethod&>(layer.quant_method()).linear();
      exact(linear.weight_scale(), get("swizzled_scales"), prefix + "weight scales");
      // alias_or_bind_derived_param: unpadded scales are written into the
      // loaded parameter's storage.
      if (loaded_scales.size(0) % 128 == 0 && loaded_scales.size(1) % 4 == 0 &&
          linear.weight_scale().data_ptr() != loaded_scales.data_ptr())
        throw std::runtime_error(prefix + "unpadded weight scales left the loaded storage");
      for (int row = 0; fixture.contains(prefix + "row" + std::to_string(row) + ".input"); ++row) {
        const auto key = "row" + std::to_string(row) + ".";
        auto input = get(key + "input");
        auto activation = linear.quantize(input);
        exact(activation.values, get(key + "values"), prefix + key + "packed activation");
        // Padding rows/columns in FlashInfer's scale buffer are unspecified.
        const auto m = input.size(0), k = input.size(1);
        const auto valid = [&](const at::Tensor& scales) {
          return scales.reshape({(m + 127) / 128, (k / 16 + 3) / 4, 32, 4, 4})
              .permute({0, 3, 2, 1, 4}).contiguous()
              .reshape({(m + 127) / 128 * 128, (k / 16 + 3) / 4 * 4})
              .narrow(0, 0, m).narrow(1, 0, k / 16);
        };
        exact(valid(activation.scales), valid(get(key + "scales")), prefix + key + "active scales");
        exact(layer.forward(input), get(key + "output"), prefix + key + "eager output");
        // Replay must consume new input values at the captured addresses.
        at::cuda::CUDAGraph graph;
        graph.capture_begin();
        auto output = layer.forward(input);
        graph.capture_end();
        input.copy_(get(key + "input2"));
        graph.replay();
        exact(output, get(key + "output2"), prefix + key + "graph output");
        ++cases;
      }
    }
    if (!cases) throw std::runtime_error("empty NVFP4 CuTe fixture");
    std::cout << "PASS " << cases << " NVFP4 CuTe weight/quantizer/eager/graph cases\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
