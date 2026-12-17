#include "qvac_grid/kernels/fused_kv_materialize.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <cstring>
#include <iostream>

using namespace qvac_grid;
namespace {
struct Fixture {
  SafetensorsFile file;
  explicit Fixture(const std::filesystem::path& path) : file(path) {}
  at::Tensor get(const std::string& name) const {
    const auto& info = file.tensor(name);
    auto dtype = info.dtype == "BF16" ? at::kBFloat16 : info.dtype == "F16" ? at::kHalf :
        info.dtype == "F32" ? at::kFloat : info.dtype == "I32" ? at::kInt : at::kLong;
    auto host = at::empty(info.shape, at::TensorOptions().dtype(dtype));
    const auto bytes = file.data(name);
    if (bytes.size() != host.nbytes()) throw std::runtime_error("Fixture dtype mismatch");
    std::memcpy(host.data_ptr(), bytes.data(), bytes.size());
    return host.to(at::Device(at::kCUDA, 0));
  }
};
void equal(const at::Tensor& actual, const at::Tensor& expected, const std::string& label) {
  if (actual.sizes() != expected.sizes() || !at::equal(actual, expected))
    throw std::runtime_error(label + " differs from T" +
        (actual.numel() && actual.sizes() == expected.sizes() ? "; max=" + std::to_string(
            (actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>()) : ""));
}
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  if (!c10::cuda::device_count()) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), manifest.parent_path());
    PackageKernels kernels(package, 0);
    for (const auto& entry : std::filesystem::directory_iterator(argv[2])) {
      if (!entry.is_directory()) continue;
      std::cout << entry.path().filename() << " starting" << std::endl;
      Fixture weights(entry.path() / "weights.safetensors");
      auto metadata = weights.get("metadata").cpu();
      const auto* m = metadata.data_ptr<std::int64_t>();
      auto qkv = weights.get("weight"), norm = weights.get("norm"), eps = weights.get("eps").cpu();
      auto rotary = std::make_shared<RotaryEmbedding>(RotaryEmbeddingOptions{.head_size=m[2], .rotary_dim=m[3],
          .max_position=32, .base=10000, .device=at::Device(at::kCUDA, 0)});
      std::vector<FusedKVMaterializeLayer> layers;
      for (std::int64_t i = 0; i < m[0]; ++i)
        layers.push_back({qkv[i], norm[i], rotary, m[4], m[1], m[2], eps[i].item<double>()});
      FusedKVMaterializeHelper helper(kernels, layers, rotary, m[1], m[2], qkv.device(), 80);
      equal(rotary->cos_sin_cache, weights.get("table"), "startup rotary reservation");
      for (int step = 0; step < 6; ++step) {
        Fixture f(entry.path() / ("step-" + std::to_string(step) + ".safetensors"));
        auto hidden = f.get("v0.hidden"), positions = f.get("v0.positions");
        std::vector<at::Tensor> keys, values;
        auto write = [&](std::int64_t i, const at::Tensor& k, const at::Tensor& v) {
          if (static_cast<std::int64_t>(keys.size()) != i) throw std::runtime_error("Layer callback order differs");
          keys.push_back(k.clone()); values.push_back(v.clone());
        };
        auto run = [&] { keys.clear(); values.clear(); helper.materialize(hidden, positions, write); };
        auto check = [&](const std::string& prefix) {
          if (static_cast<std::int64_t>(keys.size()) != (hidden.size(0) ? m[0] : 0))
            throw std::runtime_error("Materialize callback count differs");
          for (std::size_t i = 0; i < keys.size(); ++i) {
            equal(keys[i], f.get(prefix + "k." + std::to_string(i)), "context key");
            equal(values[i], f.get(prefix + "v." + std::to_string(i)), "context value");
          }
        };
        run(); check("v0.");
        hidden = f.get("v1.hidden"); positions = f.get("v1.positions");
        run(); check("v1.");
        hidden = f.get("v0.hidden"); positions = f.get("v0.positions");
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        auto stream = c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard sg(stream);
        run(); check("v0.");
        at::cuda::CUDAGraph graph;
        graph.capture_begin(); run(); graph.capture_end();
        for (int version = 0; version < 2; ++version) {
          const auto prefix = "v" + std::to_string(version) + ".";
          hidden.copy_(f.get(prefix + "hidden")); positions.copy_(f.get(prefix + "positions"));
          graph.replay(); check(prefix);
        }
      }
      Fixture eager(entry.path() / "eager.safetensors");
      FusedKVMaterializeHelper no_hint(kernels, layers, rotary, m[1], m[2], qkv.device());
      no_hint.materialize(eager.get("hidden"), eager.get("positions"),
          [&](std::int64_t i, const at::Tensor& k, const at::Tensor& v) {
            equal(k, eager.get("k." + std::to_string(i)), "no-hint key");
            equal(v, eager.get("v." + std::to_string(i)), "no-hint value");
          });
      equal(rotary->cos_sin_cache, eager.get("table"), "eager rotary reservation");
      bool rejected = false;
      try { helper.materialize(eager.get("hidden"), eager.get("positions").slice(0, 0, 1), {}); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("positions mismatch did not reject");
      std::cout << entry.path().filename() << " exact eager/growth/replay PASS" << std::endl;
    }
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
  return 0;
}
