#include <ATen/ATen.h>
#include <c10/core/Device.h>
#include <c10/core/ScalarType.h>
#include <c10/util/Exception.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "qvac_grid/kernels/aot_ops.h"

namespace {

bool process_maps_python_runtime() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("libpython") != std::string::npos) {
      return true;
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " /path/to/libsgl_kernel_common_ops_sm90a.so\n";
      return 2;
    }

    qvac_grid::AotOps qvac_grid_ops(argv[1]);

    if (!torch::cuda::is_available()) {
      std::cerr << "CUDA is not available through LibTorch\n";
      return 3;
    }

    constexpr int64_t rows = 8;
    constexpr int64_t width = 2560;
    constexpr double eps = 1.0e-6;

    torch::manual_seed(7);
    const auto options = torch::TensorOptions()
                             .device(torch::kCUDA)
                             .dtype(torch::kBFloat16);
    const at::Tensor input = torch::randn({rows, width}, options);
    const at::Tensor weight = torch::randn({width}, options);
    at::Tensor actual = torch::empty_like(input);

    qvac_grid_ops.rmsnorm(actual, input, weight, eps, false);

    const at::Tensor input_f32 = input.to(torch::kFloat32);
    const at::Tensor variance = input_f32.square().mean(-1, true);
    const at::Tensor expected =
        (input_f32 * torch::rsqrt(variance + eps) * weight.to(torch::kFloat32))
            .to(torch::kBFloat16);

    const double max_abs_error =
        (actual.to(torch::kFloat32) - expected.to(torch::kFloat32))
            .abs()
            .max()
            .item<double>();
    const bool matches = torch::allclose(actual, expected, 2.0e-2, 2.0e-2);

    const at::Tensor gemma_weight = torch::randn({width}, options);
    at::Tensor gemma_actual = torch::empty_like(input);
    qvac_grid_ops.gemma_rmsnorm(
        gemma_actual, input, gemma_weight, eps, false);
    const at::Tensor gemma_expected =
        (input_f32 * torch::rsqrt(variance + eps) *
         (1.0 + gemma_weight.to(torch::kFloat32)))
            .to(torch::kBFloat16);
    const bool gemma_matches =
        torch::allclose(gemma_actual, gemma_expected, 2.0e-2, 2.0e-2);

    const at::Tensor gated_input = torch::randn({rows, width * 2}, options);
    at::Tensor gated_actual = torch::empty({rows, width}, options);
    qvac_grid_ops.silu_and_mul(gated_actual, gated_input);
    const auto gated_halves = gated_input.chunk(2, -1);
    const at::Tensor gated_expected =
        torch::silu(gated_halves[0]) * gated_halves[1];
    const bool gated_matches =
        torch::allclose(gated_actual, gated_expected, 2.0e-2, 2.0e-2);

    constexpr int64_t experts = 512;
    constexpr int64_t selected_experts = 10;
    const at::Tensor router_logits = torch::randn(
        {rows, experts},
        torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
    at::Tensor topk_weights = torch::empty(
        {rows, selected_experts},
        torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32));
    at::Tensor topk_indices = torch::empty(
        {rows, selected_experts},
        torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32));
    qvac_grid_ops.topk_softmax(
        topk_weights, topk_indices, router_logits, true);
    const at::Tensor expected_probs = torch::softmax(router_logits, -1);
    const at::Tensor selected_probs =
        expected_probs.gather(-1, topk_indices.to(torch::kLong));
    const at::Tensor renormalized_probs =
        selected_probs / selected_probs.sum(-1, true);
    const bool topk_matches =
        torch::allclose(topk_weights, renormalized_probs, 1.0e-5, 1.0e-5);
    const bool topk_sums_to_one = torch::allclose(
        topk_weights.sum(-1), torch::ones({rows}, topk_weights.options()),
        1.0e-5, 1.0e-5);

    const bool python_runtime_mapped = process_maps_python_runtime();

    std::cout << "backend=libtorch+sgl_kernel_aot\n"
              << "device=" << input.device() << "\n"
              << "operator=sgl_kernel::rmsnorm\n"
              << "shape=" << rows << "x" << width << "\n"
              << "max_abs_error=" << max_abs_error << "\n"
              << "rmsnorm_matches_reference=" << (matches ? "true" : "false") << "\n"
              << "gemma_rmsnorm_matches_reference="
              << (gemma_matches ? "true" : "false") << "\n"
              << "silu_and_mul_matches_reference="
              << (gated_matches ? "true" : "false") << "\n"
              << "topk_softmax_matches_reference="
              << (topk_matches ? "true" : "false") << "\n"
              << "topk_softmax_sums_to_one="
              << (topk_sums_to_one ? "true" : "false") << "\n"
              << "python_runtime_mapped="
              << (python_runtime_mapped ? "true" : "false") << "\n";
    return matches && gemma_matches && gated_matches && topk_matches &&
            topk_sums_to_one && !python_runtime_mapped
        ? 0
        : 4;
  } catch (const c10::Error& error) {
    std::cerr << error.what() << "\n";
    return 5;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 6;
  }
}
