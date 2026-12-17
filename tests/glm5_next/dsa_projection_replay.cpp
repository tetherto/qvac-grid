#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/layers/attention/dsa_indexer.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* dir = std::getenv("QVAC_GRID_TEST_DSA_PROJECTION_FIXTURE");
    if (!manifest || !dir) { std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest/projection fixture required\n"; return 77; }
    const c10::cuda::CUDAGuard guard(0);
    at::globalContext().setAllowTF32CuBLAS(false);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    TorchCheckpoint fixture(dir);
    const auto check = [](const at::Tensor& actual, const at::Tensor& expected, const std::string& what) {
      if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
          !at::equal(actual.contiguous().view(at::kByte), expected.contiguous().view(at::kByte))) {
        if (actual.numel() && actual.sizes() == expected.sizes())
          std::cerr << what << " max_abs=" << (actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>() << '\n';
        throw std::runtime_error("pinned indexer projection differs: " + what);
      }
    };
    int rotations = 0;
    for (; fixture.contains("rotate" + std::to_string(rotations) + ".step0.x"); ++rotations) {
      const auto p = "rotate" + std::to_string(rotations) + ".";
      auto x = fixture.load(p + "step0.x", device);
      check(dsa_indexer_rotate(kernels, x), fixture.load(p + "step0.y", device), p);
      const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
      cudaDeviceSynchronize();
      at::Tensor result;
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      result = dsa_indexer_rotate(kernels, x); graph.capture_end();
      for (int step : {1, 0}) {
        const auto stage = p + "step" + std::to_string(step) + ".";
        x.copy_(fixture.load(stage + "x", device)); graph.replay();
        check(result, fixture.load(stage + "y", device), stage);
      }
    }
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto p = "case" + std::to_string(cases) + ".";
      const auto meta = fixture.load(p + "meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      ModelWeights weights;
      LinearOptions linear;
      linear.device = device; linear.kernels = &kernels;
      const std::string prefix = "model.layers.3.self_attn.indexer";
      DsaIndexerKPool indexer(weights, prefix, {m[2],m[3],m[0],m[1],m[4],m[5],bool(m[6])}, linear, kernels);
      glm5_next_load_weights(weights, [&](auto&& visit) {
        for (const auto& [name, param] : weights.parameters) {
          const auto suffix = name.substr(prefix.size() + 1);
          visit("model.language_model.layers.3.self_attn.indexer." + suffix,
              [&] { return fixture.load(p + "weight." + suffix, device); });
        }
      }, 4, false);
      // The frozen source preserves checkpoint dtype; the loaded parameter is
      // FP32 after copy-on-load.
      check(indexer.compression_ape(), fixture.load(p + "weight.index_kpool_compress_ape", device).to(at::kFloat), p + "APE");
      auto q = fixture.load(p + "step0.q_lora", device), x = fixture.load(p + "step0.x", device);
      const auto verify = [&](const DsaIndexerProjection& result, int step) {
        const auto s = p + "step" + std::to_string(step) + ".";
        for (const auto& [name, tensor] : std::vector<std::pair<std::string, at::Tensor>>{
            {"query",result.query},{"key",result.key},{"gate_score",result.gate_score},
            {"head_weights",result.head_weights},{"q_fp8",result.q_fp8},{"q_scale",result.q_scale},
            {"logits_weights",result.logits_weights}})
          check(tensor, fixture.load(s + name, device), s + name);
      };
      verify(indexer.project(q, x), 0);
      const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
      cudaDeviceSynchronize();
      DsaIndexerProjection result;
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      result = indexer.project(q, x); graph.capture_end();
      for (int step : {1, 0}) {
        const auto s = p + "step" + std::to_string(step) + ".";
        q.copy_(fixture.load(s + "q_lora", device)); x.copy_(fixture.load(s + "x", device));
        graph.replay(); verify(result, step);
      }
      std::cout << p << "exact seven outputs eager + two graph replays\n";
    }
    if (!cases || !rotations) throw std::runtime_error("empty projection fixture");
    std::cout << "PASS " << rotations << " exact rotation cases, " << cases << " exact indexer projections\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
