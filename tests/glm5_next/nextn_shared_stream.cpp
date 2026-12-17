#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/glm5_next/glm5_next_nextn.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>

using namespace qvac_grid;

int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* model = std::getenv("QVAC_GRID_TEST_GLM5_NEXT_MODEL");
    if (!manifest || !model) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: GLM checkpoint and kernel package required\n";
      return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto config = Glm5NextConfig::from_model_directory(model);
    ModelWeights weights;
    TorchCheckpoint checkpoint(model);
    // Exercise one expert owner. The collective follows the local MoE.
    Glm5NextNextNMoE moe(weights, config, kernels, device, 1, 4,
        {.enable_shared_expert_fusion = false, .ep_size = 4}, c10::cuda::getStreamFromPool(false, 0));
    glm5_next_load_checkpoint(weights, checkpoint, config.integer("num_hidden_layers"),
        false, config.integer("n_routed_experts"), 0, true);

    const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    auto options = at::TensorOptions().device(device).dtype(at::kBFloat16);
    auto input = at::randn({4, config.integer("hidden_size")}, options);
    auto first = input.clone(), second = at::randn_like(first);
    auto first_expected = moe.forward(first.clone());
    auto second_expected = moe.forward(second.clone());
    at::cuda::CUDAGraph graph;
    at::Tensor output;
    {
      ModelCaptureMode capture;
      moe.forward(input);
      C10_CUDA_CHECK(cudaDeviceSynchronize());
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      output = moe.forward(input);
      graph.capture_end();
    }
    for (const auto& pair : {std::pair{first, first_expected}, std::pair{second, second_expected}}) {
      input.copy_(pair.first);
      graph.replay();
      if (!input.equal(pair.first) || !output.equal(pair.second))
        throw std::runtime_error("NEXTN shared and routed experts must read the same input on replay");
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
