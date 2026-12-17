#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"

#include <ATen/Functions.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

std::uint64_t boundary_hash(const at::Tensor& tensor) {
  at::Tensor sample = tensor.dim() == 1
      ? tensor
      : at::cat({tensor.select(0, 0).flatten(),
                 tensor.select(0, tensor.size(0) - 1).flatten()});
  sample = sample.cpu().contiguous().view(at::kByte);
  const auto* bytes = sample.const_data_ptr<std::uint8_t>();
  std::uint64_t result = 14695981039346656037ULL;
  for (std::int64_t index = 0; index < sample.numel(); ++index) {
    result ^= bytes[index];
    result *= 1099511628211ULL;
  }
  return result;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    qvac_grid::DeepseekV4Weights weights(
        argv[1], config, 0, 4, at::Device(at::kCUDA, 0));
    weights.load_target(1);

    const auto& gate_up = weights.tensor(
        "model.layers.0.mlp.experts.gate_up_proj.weight");
    const auto& down = weights.tensor(
        "model.layers.0.mlp.experts.down_proj.weight");
    const auto& shared_gate_up = weights.tensor(
        "model.layers.0.mlp.shared_experts.gate_up_proj.weight");
    const auto& dense_scale = weights.tensor(
        "model.layers.0.self_attn.wq_b.weight_scale_inv");
    const auto& expert_scale = weights.tensor(
        "model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv");
    require(gate_up.sizes() == at::IntArrayRef({256, 1024, 2048}),
            "expert gate/up packing shape mismatch");
    require(down.sizes() == at::IntArrayRef({256, 4096, 256}),
            "expert down packing shape mismatch");
    require(shared_gate_up.sizes() == at::IntArrayRef({1024, 4096}),
            "shared expert gate/up packing shape mismatch");
    require(dense_scale.scalar_type() == at::kFloat,
            "dense MXFP8 scale was not materialized for DeepGEMM");
    require(expert_scale.scalar_type() == at::kFloat8_e8m0fnu,
            "routed Marlin scale representation changed");
    require(weights.contains("model.embed_tokens.weight") &&
                weights.contains("model.norm.weight") &&
                weights.contains("lm_head.weight"),
            "non-layer target parameters were not loaded");
    require(!weights.contains("model.layers.1.input_layernorm.weight"),
            "layer limit loaded an extra layer");
    const auto embed_hash =
        boundary_hash(weights.tensor("model.embed_tokens.weight"));
    const auto norm_hash = boundary_hash(weights.tensor("model.norm.weight"));
    const auto head_hash = boundary_hash(weights.tensor("lm_head.weight"));
    require(embed_hash == 2984422161489609427ULL,
            "embedding boundary numerical fixture mismatch");
    require(norm_hash == 6113234281993075810ULL,
            "final norm numerical fixture mismatch");
    require(head_hash == 13677642112577863588ULL,
            "LM-head boundary numerical fixture mismatch");

    std::cout << "component=deepseek_v4_weights\n"
              << "layer_limit=1\n"
              << "tp_rank=0\n"
              << "tp_size=4\n"
              << "tensor_count=" << weights.tensor_count() << "\n"
              << "allocated_bytes=" << weights.allocated_bytes() << "\n"
              << "embed_boundary_fnv1a=" << embed_hash << "\n"
              << "norm_fnv1a=" << norm_hash << "\n"
              << "lm_head_boundary_fnv1a=" << head_hash << "\n"
              << "expert_gate_up_shape=256x1024x2048\n"
              << "expert_down_shape=256x4096x256\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_weights_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
