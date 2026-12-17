// Runners without an explicit pool capture into the process-global graph memory
// pool; an explicit pool is kept; a fully released global id is never handed
// out again. No CUDA calls.
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/graph_memory_pool.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"

#include <ATen/cuda/CUDAGraph.h>

#include <iostream>
#include <stdexcept>

int main() {
  try {
    using qvac_grid::BreakableCudaGraph;
    using qvac_grid::SpeculativeCudaGraphRunner;
    const c10::MempoolId_t none{0, 0};
    c10::MempoolId_t first = none;
    {
      auto held = qvac_grid::global_graph_memory_pool();
      first = *held;
      if (first == none) throw std::runtime_error("global graph pool has no id");
      BreakableCudaGraph prefill({0});
      SpeculativeCudaGraphRunner verify(0);
      if (prefill.pool() != first || verify.pool() != first)
        throw std::runtime_error("default runners do not share the global graph pool");
      const auto own = at::cuda::graph_pool_handle();
      BreakableCudaGraph explicit_graph({0}, {}, own);
      SpeculativeCudaGraphRunner explicit_runner(0, own);
      if (explicit_graph.pool() != own || explicit_runner.pool() != own || own == first)
        throw std::runtime_error("explicit graph pool was replaced");
      held.reset();
      if (*qvac_grid::global_graph_memory_pool() != first)
        throw std::runtime_error("live runners must keep the global graph pool");
    }
    if (*qvac_grid::global_graph_memory_pool() == first)
      throw std::runtime_error("released global graph pool id was reused");
    std::cout << "graph memory pool: default runners share one pool\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "graph memory pool test failed: " << e.what() << '\n';
    return 1;
  }
}
