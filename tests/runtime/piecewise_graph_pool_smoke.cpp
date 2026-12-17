// Interleave replayed segments and first-time shape captures in a shared pool.
// Eager bridges must remain valid even when later captures reuse pool blocks.
#include "qvac_grid/model_executor/piecewise_cuda_graph.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

int main() {
  try {
    const c10::cuda::CUDAGuard guard(0);
    auto pool = std::make_shared<qvac_grid::PiecewiseGraphPool>();
    qvac_grid::PiecewiseCudaGraph producer, consumer;
    producer.set_pool(pool); consumer.set_pool(pool);
    const auto options = at::TensorOptions().device(at::kCUDA, 0).dtype(at::kFloat);
    const auto work = [](const auto& x) {
      return qvac_grid::PiecewiseCudaGraph::Tensors{x[0] * 2, x[0] + 3};
    };
    for (int repeat = 0; repeat < 40; ++repeat) {
      const int width = 16 * (1 + repeat % 7);
      auto x = at::arange(width * 8, options).view({8, width}) + repeat;
      (void)producer.run({x}, work);  // first capture or a replay
      auto bridge = producer.run({x}, work);
      // A changing auxiliary shape forces captures between producer replays.
      auto extra = at::full({repeat + 1, width}, repeat, options);
      auto result = consumer.run({bridge[0], bridge[1], extra}, [](const auto& in) {
        return qvac_grid::PiecewiseCudaGraph::Tensors{in[0] + in[1] + in[2].sum()};
      });
      const auto expected = x * 3 + 3 + repeat * (repeat + 1) * width;
      if (!at::equal(result[0], expected))
        throw std::runtime_error("mixed capture/replay corrupted an eager bridge");
      // Stride variations of the same logical shape must use canonical bridges.
      auto strided = x.transpose(0, 1).contiguous().transpose(0, 1);
      auto out = producer.run({strided}, work);
      if (!at::equal(out[0], x * 2) || !at::equal(out[1], x + 3))
        throw std::runtime_error("non-contiguous bridge changed values");
    }
    // Some kernels lazily retain masks/workspaces. Warmup must allocate
    // those outside the shared graph pool: an older graph still owns raw
    // pointers into blocks which the allocator considers free between captures.
    qvac_grid::PiecewiseCudaGraph before_constant, uses_constant;
    auto constants_pool = std::make_shared<qvac_grid::PiecewiseGraphPool>();
    before_constant.set_pool(constants_pool); uses_constant.set_pool(constants_pool);
    at::Tensor constant;
    for (int repeat = 0; repeat < 12; ++repeat) {
      auto x = at::full({8, 64}, repeat + 1, options);
      auto bridge = before_constant.run({x}, [](const auto& in) {
        return qvac_grid::PiecewiseCudaGraph::Tensors{in[0] * 2};
      });
      auto output = uses_constant.run(bridge, [&](const auto& in) {
        if (!constant.defined()) constant = at::full_like(in[0], 7);
        return qvac_grid::PiecewiseCudaGraph::Tensors{in[0] + constant};
      });
      if (!at::equal(output[0], x * 2 + 7) || !at::equal(constant, at::full_like(x, 7)))
        throw std::runtime_error("replay corrupted a persistent warmup allocation");
    }
    std::cout << "component=piecewise_graph_pool status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
