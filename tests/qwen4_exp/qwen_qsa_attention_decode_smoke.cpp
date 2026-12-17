#include "qvac_grid/models/qwen4_exp/qwen_qsa_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include <ATen/ATen.h>
#include <torch/torch.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qvac_grid/models/qwen4_exp/qwen_full_attention_prepare.h"
#include <cmath>
#include "qvac_grid/models/qwen4_exp/qwen_qsa_attention_decode.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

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
    qvac_grid::QsaAttnBackend backend;
    qvac_grid::ForwardContextScope context(qvac_grid::ForwardContext{backend});
    if (argc < 4 || argc > 5) {
      std::cerr << "usage: " << argv[0]
                << " MODEL_DIRECTORY QWEN_PACKAGE_MANIFEST QSA_AOT_MODULE [TP=2]\n";
      return 2;
    }
    const std::int64_t tensor_parallel_size = argc == 5 ? std::stoll(argv[4]) : 2;
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    at::manual_seed(20260912);
    const at::Device device(at::kCUDA, 0);
    // The Qwen4Exp kernel package compiles its Triton kernels at run time.
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const std::string prefix = "model.language_model.layers.3.self_attn.";
    const auto config = qvac_grid::QwenModelConfig::from_model_directory(argv[1]);
    qvac_grid::QwenFullAttentionPrepare prepare(
        checkpoint, config, prefix, device, 0, tensor_parallel_size, 16);
    const auto local_heads = config.num_attention_heads / tensor_parallel_size;
    const auto output_weight = checkpoint.load_narrow(prefix + "o_proj.weight", 1,
        0, local_heads * config.head_dim, device);
    std::vector<at::Tensor> keys, values;
    auto dense_reference = [&](const at::Tensor &hidden, const at::Tensor &positions) {
      const auto qkv = prepare.forward_reference(hidden, positions);
      keys.push_back(qkv.key); values.push_back(qkv.value);
      auto scores = at::matmul(qkv.query.view({local_heads, config.head_dim}).to(at::kFloat),
          at::cat(keys).to(at::kFloat).transpose(0, 1)) / std::sqrt(double(config.head_dim));
      auto attended = at::matmul(at::softmax(scores, -1), at::cat(values).to(at::kFloat));
      attended *= at::sigmoid(qkv.gate.view({local_heads, config.head_dim}).to(at::kFloat));
      return at::linear(attended.to(hidden.scalar_type()).view({1, -1}), output_weight);
    };
    qvac_grid::QwenQsaAttentionDecode sparse(
        checkpoint, qvac_grid::QwenModelConfig::from_model_directory(checkpoint.model_directory()), prefix, argv[3], device, 0, tensor_parallel_size, 1,
        2052);
    const at::Tensor state = at::zeros(
        {1}, at::TensorOptions().device(device).dtype(at::kInt));

    double short_error = 0.0;
    for (std::int64_t position = 0; position < 4; ++position) {
      const at::Tensor hidden =
          at::randn(
              {1, 2560},
              at::TensorOptions().device(device).dtype(at::kFloat))
              .to(at::kBFloat16);
      const at::Tensor positions = at::full(
          {3, 1}, position,
          at::TensorOptions().device(device).dtype(at::kLong));
      const at::Tensor dense_output = dense_reference(hidden, positions);
      const at::Tensor sparse_output = sparse.forward(hidden, positions, state);
      short_error = std::max(
          short_error,
          (dense_output.to(at::kFloat) - sparse_output.to(at::kFloat))
              .abs()
              .max()
              .item<double>());
    }

    sparse.reset_state();
    const std::int64_t prefix_tokens = 2051;
    const at::Tensor long_hidden =
        at::randn(
            {prefix_tokens + 1, 2560},
            at::TensorOptions().device(device).dtype(at::kFloat))
            .to(at::kBFloat16);
    const at::Tensor base_positions = at::arange(
        prefix_tokens,
        at::TensorOptions().device(device).dtype(at::kLong));
    sparse.seed_prefix(
        long_hidden.narrow(0, 0, prefix_tokens),
        base_positions.repeat({3, 1}),
        0);
    const at::Tensor long_output = sparse.forward(
        long_hidden.narrow(0, prefix_tokens, 1),
        at::full(
            {3, 1}, prefix_tokens,
            at::TensorOptions().device(device).dtype(at::kLong)),
        state);
    const at::Tensor selected = sparse.last_selected_tokens();
    const std::int64_t valid = (selected >= 0).sum().item<std::int64_t>();
    const bool finite = at::isfinite(long_output).all().item<bool>();
    const bool cache_written =
        sparse.key_cache().index({0, prefix_tokens}).abs().sum().item<double>() > 0 &&
        sparse.value_cache().index({0, prefix_tokens}).abs().sum().item<double>() > 0;
    const bool no_python = !python_runtime_mapped();

    std::cout << "component=qwen_qsa_attention_decode\n"
              << "tensor_parallel_size=" << tensor_parallel_size << "\n"
              << "dense_equivalence_steps=4\n"
              << "dense_equivalence_max_abs_error=" << short_error << "\n"
              << "sparse_sequence_length=2052\n"
              << "selected_tokens=" << valid << "\n"
              << "output_shape=" << long_output.sizes() << "\n"
              << "cache_written=" << (cache_written ? "true" : "false") << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n"
              << "python_runtime_mapped=" << (no_python ? "false" : "true")
              << "\n";
    return short_error <= 0.03125 && valid == 2048 && cache_written && finite && no_python
               ? 0
               : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
