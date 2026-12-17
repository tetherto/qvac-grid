#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include <dlfcn.h>
#include <iostream>
#include <torch/torch.h>

// Interpose only in this executable: exercise a driver allocation failure
// without exhausting a shared GPU. Keep track of the raw graph's lifetime.
namespace {
bool fail_next = false;
cudaGraph_t failed_graph = nullptr;
int destroyed = 0;
}
extern "C" cudaError_t cudaGraphInstantiateWithFlags(
    cudaGraphExec_t *exec, cudaGraph_t graph, unsigned long long flags) {
  if (fail_next) {
    fail_next = false;
    failed_graph = graph;
    *exec = nullptr;
    return cudaErrorMemoryAllocation;
  }
  static auto real = reinterpret_cast<decltype(&cudaGraphInstantiateWithFlags)>(
      dlsym(RTLD_NEXT, "cudaGraphInstantiateWithFlags"));
  return real(exec, graph, flags);
}
extern "C" cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
  if (graph && graph == failed_graph) ++destroyed;
  static auto real = reinterpret_cast<decltype(&cudaGraphDestroy)>(
      dlsym(RTLD_NEXT, "cudaGraphDestroy"));
  return real(graph);
}
int main() {
  try {
    if (!torch::cuda::is_available()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: no CUDA device\n";
      return 0;
    }
    using Graph = qvac_grid::BreakableCudaGraph;
    auto input = at::ones({32}, at::TensorOptions().device(at::kCUDA).dtype(at::kFloat));
    Graph graph({0});
    int calls = 0;
    bool rejected = false;
    try {
      graph.run({input}, [&](const Graph::Tensors &in) {
        auto out = in[0] * 2;
        if (++calls == 3) fail_next = true; // after both eager warmups
        return Graph::Tensors{out};
      });
    } catch (const c10::Error &error) {
      rejected = std::string(error.what()).find("out of memory") != std::string::npos;
    }
    if (!rejected || !failed_graph || destroyed != 1)
      throw std::runtime_error("instantiate failure lost the raw graph or original error");
    if (Graph::active() || qvac_grid::get_is_capture_mode())
      throw std::runtime_error("instantiate failure leaked capture mode");
    cudaStreamCaptureStatus status;
    if (cudaStreamIsCapturing(c10::cuda::getCurrentCUDAStream().stream(), &status) != cudaSuccess ||
        status != cudaStreamCaptureStatusNone)
      throw std::runtime_error("instantiate failure left the stream capturing");
    failed_graph = nullptr;
    auto output = graph.run({input}, [](const Graph::Tensors &in) {
      return Graph::Tensors{in[0] * 3};
    });
    if (!at::equal(output[0], input * 3))
      throw std::runtime_error("instantiate failure poisoned retry");
    std::cout << "instantiate_failure=pass raw_graph_released retry=pass\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
