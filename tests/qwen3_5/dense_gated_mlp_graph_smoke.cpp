// Guard against extending the NVFP4 activation completion workaround to
// ordinary linears: inspect captured nodes and verify changing-input replay.
#include "qvac_grid/layers/linear/dense_gated_mlp.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_model.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    const auto quant = qvac_grid::get_quant_config(
        argv[1], qvac_grid::Qwen3_5Model::packed_modules_mapping());
    if (quant) {
      std::cout << "SKIP: this graph regression needs an unquantized checkpoint\n";
      return 77;
    }
    const at::Device device(at::kCUDA, 0);
    const c10::cuda::CUDAGuard device_guard(device);
    const auto stream = c10::cuda::getStreamFromPool();
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    const auto config = qvac_grid::Qwen3_5TextConfig::from_model_directory(argv[1]);
    const std::filesystem::path manifest(argv[2]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    qvac_grid::PackageKernels kernels(package, 0);
    qvac_grid::AutotuneTable tuning(kernels.data("tuning"));
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const std::string prefix = "model.language_model.layers.0.mlp";
    qvac_grid::ModelWeights weights;
    weights.name_mapper = [](std::string n) { return qvac_grid::qwen3_5_parameter_name(n); };
    qvac_grid::DenseGatedMlp mlp(weights, nullptr, prefix, config.hidden_size,
        config.intermediate_size, false, kernels, tuning, device);
    qvac_grid::qwen3_5_load_checkpoint(weights, checkpoint);
    for (const std::int64_t tokens : {1, 8, 127, 4096}) {
      auto input = at::randn({tokens, config.hidden_size},
          at::TensorOptions().device(device).dtype(at::kBFloat16));
      (void)mlp.forward(input);
      stream.synchronize();
      at::cuda::CUDAGraph graph(true);
      graph.capture_begin();
      auto output = mlp.forward(input);
      graph.capture_end();
      std::size_t count = 0;
      C10_CUDA_CHECK(cudaGraphGetNodes(graph.raw_cuda_graph(), nullptr, &count));
      std::vector<cudaGraphNode_t> nodes(count);
      C10_CUDA_CHECK(cudaGraphGetNodes(graph.raw_cuda_graph(), nodes.data(), &count));
      for (auto node : nodes) {
        cudaGraphNodeType type;
        C10_CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type == cudaGraphNodeTypeEventRecord || type == cudaGraphNodeTypeWaitEvent)
          throw std::runtime_error("ordinary MLP graph contains an external event dependency");
      }
      graph.instantiate();
      const int repeats = tokens <= 8 ? 100 : 5;
      for (int repeat = 0; repeat < repeats; ++repeat) {
        input.normal_();
        const auto expected = mlp.forward(input);
        graph.replay();
        if (!at::equal(output, expected))
          throw std::runtime_error("MLP graph replay differs from eager output");
      }
      std::cout << "tokens=" << tokens << " replays=" << repeats
                << " exact=true external_events=0\n";
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "dense_gated_mlp_graph: " << error.what() << '\n';
    return 1;
  }
}
