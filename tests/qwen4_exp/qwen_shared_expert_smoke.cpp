#include <ATen/ATen.h>
#include <torch/torch.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/models/qwen4_exp/qwen_shared_expert.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace {
bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line))
    if (line.find("libpython") != std::string::npos) return true;
  return false;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3 && argc != 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY COMMON_OPS_SO [QWEN_KERNEL_MANIFEST]\n";
      return 2;
    }
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    at::manual_seed(20260912);
    const at::Device device(at::kCUDA, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    // The fused gate/add compiles at run time through the Qwen4Exp kernel
    // package named by the manifest.
    if (argc == 4) (void)qvac_grid::qwen_package_kernels(device.index(), argv[3]);
    qvac_grid::QwenSharedExpert expert(
        checkpoint,
        "model.language_model.layers.3.mlp.",
        argv[2],
        device,
        argc == 4);
    const at::Tensor input =
        at::randn(
            {argc == 4 ? 1 : 8, 2560},
            at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    at::Tensor actual;
    at::Tensor expected;
    if (argc == 4) {
      const at::Tensor routed = at::randn_like(input);
      const at::Tensor shared = expert.forward_ungated(input);
      actual = routed.clone();
      expert.gate_add_inplace(input, shared, actual);
      expected = routed + expert.forward(input);
    } else {
      actual = expert.forward(input);
      expected = expert.reference(input);
    }
    // Exact regression oracle for the pre-A3b packed GEMM path, including
    // the independent gate/up TP shards. The unfused reference above tests
    // numerical accuracy, not the operation sequence being refactored.
    const std::string prefix = "model.language_model.layers.3.mlp.";
    const auto gate = checkpoint.load(prefix + "shared_expert.gate_proj.weight", device);
    const auto up = checkpoint.load(prefix + "shared_expert.up_proj.weight", device);
    const auto down = checkpoint.load(prefix + "shared_expert.down_proj.weight", device);
    const auto output_gate = checkpoint.load(prefix + "shared_expert_gate.weight", device);
    qvac_grid::AotOps ops(argv[2]);
    int exact_cases = 0;
    for (const std::int64_t tp : {1, 2, 4}) {
      if (gate.size(0) % tp != 0) continue;
      for (std::int64_t rank = 0; rank < tp; ++rank) {
        qvac_grid::QwenSharedExpert sharded(checkpoint, prefix, argv[2], device,
                                           false, rank, tp);
        const auto local = gate.size(0) / tp;
        const auto packed_weight = at::cat({gate.narrow(0, rank * local, local),
                                            up.narrow(0, rank * local, local)}, 0);
        const auto down_weight = down.narrow(1, rank * local, local).contiguous();
        for (const std::int64_t rows : {1, 7, 32}) {
          const auto x = at::randn({rows, gate.size(1)}, input.options());
          const auto packed = at::matmul(x, packed_weight.transpose(0, 1));
          auto activated = at::empty({rows, local}, x.options());
          ops.silu_and_mul(activated, packed);
          const auto previous = at::matmul(activated, down_weight.transpose(0, 1));
          const auto ungated = sharded.forward_ungated(x);
          const auto previous_gated = previous * at::sigmoid(
              at::matmul(x, output_gate.transpose(0, 1)));
          if (!at::equal(ungated, previous) || !at::equal(sharded.forward(x), previous_gated))
            throw std::runtime_error("parallel shared expert differs from preceding native operations");
          ++exact_cases;
        }
      }
    }
    std::cout << "exact_parallel_linear_cases=" << exact_cases << "\n";
    const double error =
        (actual.to(at::kFloat) - expected.to(at::kFloat)).abs().max().item<double>();
    const bool finite = at::isfinite(actual).all().item<bool>();
    // The fused kernel accumulates the gate dot product within one
    // block; one BF16 output ULP versus separate GEMM+sigmoid is expected.
    const bool matches = error <= 0.015625;
    std::cout << "component=qwen_shared_expert\n"
              << "shape=" << actual.sizes() << "\n"
              << "max_abs_error=" << error << "\n"
              << "qvac_grid_activation_matches_reference="
              << (matches ? "true" : "false") << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "python_runtime_mapped="
              << (python_runtime_mapped() ? "true" : "false") << "\n";
    return matches && finite && !python_runtime_mapped() ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
