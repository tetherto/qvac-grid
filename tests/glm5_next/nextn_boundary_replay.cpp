#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include <ATen/Context.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& actual, const at::Tensor& expected, const std::string& name) {
  if (actual.sizes() != expected.sizes() || actual.scalar_type() != expected.scalar_type() ||
      !at::equal(actual.contiguous().reshape({-1}).view(at::kByte), expected.contiguous().reshape({-1}).view(at::kByte)))
    throw std::runtime_error("NEXTN boundary differs from pinned upstream: " + name);
}
}
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* dir = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_NEXTN_FIXTURE");
    if (!manifest || !dir) { std::cout << "QVAC_GRID_TEST_SKIPPED: NEXTN boundary fixture and manifest required\n"; return 77; }
    const c10::cuda::CUDAGuard guard(0);
    at::globalContext().setAllowTF32CuBLAS(false);
    const at::Device device(at::kCUDA, 0);
    const std::filesystem::path root(dir);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest), std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    const auto config = Glm5NextConfig::from_model_directory(root);
    ModelWeights weights;
    Glm5NextNextNBoundary boundary(weights, config, kernels, device);
    TorchCheckpoint checkpoint(root / "weights");
    glm5_next_load_checkpoint(weights, checkpoint, config.integer("num_hidden_layers"), true, 0, 0, true);
    int checks = 0;
    TorchCheckpoint fixture(root);
    for (int n : {0, 1, 8, 16, 17, 65, 257}) {
      const auto get = [&](int variant, const std::string& key) {
        return fixture.load("n" + std::to_string(n) + ".v" + std::to_string(variant) + "." + key, device);
      };
      auto embedding = get(0, "embedding"), previous = get(0, "previous"), decoder = get(0, "decoder_output");
      const auto verify = [&](int variant, const at::Tensor& fused, const at::Tensor& projected, const at::Tensor& output) {
        exact(fused, get(variant,"fused"), "fused n=" + std::to_string(n));
        exact(projected, get(variant,"projected"), "projection n=" + std::to_string(n));
        exact(output, get(variant,"output"), "output n=" + std::to_string(n));
        checks += 3;
      };
      for (int variant : {0,1}) {
        embedding.copy_(get(variant,"embedding")); previous.copy_(get(variant,"previous")); decoder.copy_(get(variant,"decoder_output"));
        auto fused = boundary.fuse_inputs(embedding,previous);
        verify(variant,fused,boundary.project_inputs(fused),boundary.normalize_output(decoder));
        exact(boundary.prepare_inputs(embedding,previous),get(variant,"projected"),"combined input"); ++checks;
      }
      if (n) {
        const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,0));
        C10_CUDA_CHECK(cudaDeviceSynchronize());
        at::cuda::CUDAGraph graph;
        graph.capture_begin(at::cuda::graph_pool_handle(),cudaStreamCaptureModeThreadLocal);
        auto fused = boundary.fuse_inputs(embedding,previous);
        auto projected = boundary.project_inputs(fused), output = boundary.normalize_output(decoder);
        graph.capture_end();
        for (int variant : {0,1}) {
          embedding.copy_(get(variant,"embedding")); previous.copy_(get(variant,"previous")); decoder.copy_(get(variant,"decoder_output"));
          graph.replay(); verify(variant,fused,projected,output);
        }
      }
      std::cout << "PASS NEXTN boundary rows=" << n << '\n';
    }
    for (const auto& inputs : std::vector<std::pair<at::Tensor,at::Tensor>>{
        {at::empty({1,config.integer("hidden_size")},at::TensorOptions().device(device)),
         at::empty({1,config.integer("hidden_size")},at::TensorOptions().device(device))},
        {at::empty({2,config.integer("hidden_size")},at::TensorOptions().device(device).dtype(at::kBFloat16)).t(),
         at::empty({2,config.integer("hidden_size")},at::TensorOptions().device(device).dtype(at::kBFloat16)).t()}}) {
      bool rejected = false;
      try { boundary.prepare_inputs(inputs.first,inputs.second); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("NEXTN accepted invalid fused EH inputs");
    }
    std::cout << "PASS " << checks << " exact NEXTN boundary checks, invalid layouts rejected\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
