#include <ATen/ATen.h>
#include <torch/torch.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qvac_grid/models/qwen4_exp/qwen_full_attention_prepare.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

namespace {

bool python_runtime_mapped() {
  std::ifstream maps("/proc/self/maps");
  std::string line;
  while (std::getline(maps, line)) {
    if (line.find("libpython") != std::string::npos) return true;
  }
  return false;
}

double max_error(const at::Tensor& x, const at::Tensor& y) {
  return (x.to(at::kFloat) - y.to(at::kFloat)).abs().max().item<double>();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 3 || argc > 4) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY QWEN_PACKAGE_MANIFEST [TP=2]\n";
      return 2;
    }
    const std::int64_t tensor_parallel_size = argc == 4 ? std::stoll(argv[3]) : 2;
    if (!torch::cuda::is_available()) {
      throw std::runtime_error("CUDA is unavailable through LibTorch");
    }
    at::manual_seed(20260912);
    const at::Device device(at::kCUDA, 0);
    // The Qwen4Exp kernel package compiles its Triton kernels at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    qvac_grid::QwenFullAttentionPrepare prepare(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()),
        "model.language_model.layers.3.self_attn.",
        device,
        0,
        tensor_parallel_size,
        4096);
    const at::Tensor hidden =
        at::randn({4, 2560}, at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor text_positions = at::tensor(
        {17, 18, 100, 1023},
        at::TensorOptions().device(device).dtype(at::kLong));
    const at::Tensor positions = text_positions.unsqueeze(0).repeat({3, 1});
    const qvac_grid::QwenPreparedQkv upstream = prepare.forward(hidden, positions);
    const qvac_grid::QwenPreparedQkv reference =
        prepare.forward_reference(hidden, positions);

    const double q_error = max_error(upstream.query, reference.query);
    const double k_error = max_error(upstream.key, reference.key);
    const double v_error = max_error(upstream.value, reference.value);
    const double gate_error = max_error(upstream.gate, reference.gate);
    const bool finite = at::isfinite(upstream.query).all().item<bool>() &&
                        at::isfinite(upstream.key).all().item<bool>();
    const bool matches = q_error <= 0.03125 && k_error <= 0.03125 &&
                         v_error == 0.0 && gate_error == 0.0;
    std::cout << "component=qwen_full_attention_prepare\n"
              << "tensor_parallel_size=" << tensor_parallel_size << "\n"
              << "local_query_heads=" << upstream.query.size(1) / 256 << "\n"
              << "local_kv_heads=1\n"
              << "query_shape=" << upstream.query.sizes() << "\n"
              << "key_shape=" << upstream.key.sizes() << "\n"
              << "query_max_abs_error=" << q_error << "\n"
              << "key_max_abs_error=" << k_error << "\n"
              << "value_max_abs_error=" << v_error << "\n"
              << "gate_max_abs_error=" << gate_error << "\n"
              << "upstream_cubin_matches_reference="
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
