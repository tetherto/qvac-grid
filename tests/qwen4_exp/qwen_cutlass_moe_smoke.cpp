#include <ATen/ATen.h>
#include <torch/torch.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qvac_grid/layers/moe/triton_runner.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace {

bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("libpython") != std::string::npos) return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3 || argc > 6) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY COMMON_OPS_SO [LOCAL_EXPERTS] [TOKENS]"
                   " [QWEN_KERNEL_MANIFEST]\n";
      return 2;
    }
    if (!torch::cuda::is_available()) {
      throw std::runtime_error("CUDA is unavailable through LibTorch");
    }
    at::manual_seed(20260912);
    const at::Device device(at::kCUDA, 0);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const std::int64_t local_experts = argc >= 4 ? std::stoll(argv[3]) : 8;
    const std::int64_t tokens = argc >= 5 ? std::stoll(argv[4]) : 8;
    if (local_experts < 8 || local_experts > 256)
      throw std::invalid_argument("LOCAL_EXPERTS must be between 8 and 256");
    if (tokens < 1 || tokens > 64)
      throw std::invalid_argument("TOKENS must be between 1 and 64");
    // The Triton MoE kernels compile at run time through the Qwen4Exp kernel
    // package named by the manifest.
    if (argc == 6) (void)qvac_grid::qwen_package_kernels(device.index(), argv[5]);
    qvac_grid::TritonRunnerCore experts(
        checkpoint,
        "model.language_model.layers.3.mlp.",
        argv[2],
        device,
        0,
        local_experts,
        qvac_grid::MoeRunnerConfig{.num_experts = 512, .num_local_experts = local_experts,
          .hidden_size = 2560, .intermediate_size_per_partition = 640,
          .top_k = local_experts == 256 ? 10 : 1},
        argc == 6 ? &qvac_grid::qwen_package_kernels(device.index()) : nullptr,
        argc == 6, tokens);
    const at::Tensor input =
        (at::randn({tokens, 2560}, at::TensorOptions().device(device).dtype(at::kFloat)) *
         0.2)
            .to(at::kBFloat16);
    const std::int64_t topk = local_experts == 256 ? 10 : 1;
    const at::Tensor ids = topk == 10
        ? at::arange(
              tokens * topk,
              at::TensorOptions().device(device).dtype(at::kInt))
              .remainder(local_experts)
              .view({tokens, topk})
        : (at::arange(
               tokens, at::TensorOptions().device(device).dtype(at::kInt)) *
           (local_experts == 64 ? 7 : 1))
              .remainder(local_experts)
              .view({tokens, 1});
    at::Tensor weights = at::ones(
        {tokens, topk}, at::TensorOptions().device(device).dtype(at::kFloat));
    weights.div_(weights.sum(1, true));
    const at::Tensor actual = experts.forward(input, weights, ids);
    const at::Tensor expected = experts.reference(input, weights, ids);
    const at::Tensor difference =
        actual.to(at::kFloat) - expected.to(at::kFloat);
    const double max_error = difference.abs().max().item<double>();
    const double relative_l2 =
        difference.square().sum().sqrt().item<double>() /
        expected.to(at::kFloat).square().sum().sqrt().item<double>();
    const bool finite = at::isfinite(actual).all().item<bool>();
    // Two W8A8 GEMMs intentionally include activation quantization absent from
    // the dequantized FP32 reference; relative L2 is the useful parity metric.
    const bool matches = relative_l2 < 0.08;
    std::cout << "component=qwen_cutlass_fp8_experts\n"
              << "real_experts=" << local_experts << "\n"
              << "tokens=" << tokens << "\n"
              << "topk=" << topk << "\n"
              << "output_shape=" << actual.sizes() << "\n"
              << "max_abs_error=" << max_error << "\n"
              << "relative_l2_error=" << relative_l2 << "\n"
              << "aot_moe_matches_dequant_reference="
              << (matches ? "true" : "false") << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "python_runtime_mapped="
              << (python_runtime_mapped() ? "true" : "false") << "\n";
    return finite && matches && !python_runtime_mapped() ? 0 : 3;
  } catch (const c10::Error& error) {
    std::cerr << error.what() << "\n";
    return 4;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 5;
  }
}
