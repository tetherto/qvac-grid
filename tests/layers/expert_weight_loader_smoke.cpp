#include "qvac_grid/layers/moe/expert_partition.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_non_expert_weights.h"
#include <iostream>
using namespace qvac_grid;
int main() {
  try {
    int cases = 0;
    for (const auto tp : {1, 2, 4}) for (int rank = 0; rank < tp; ++rank)
      for (const bool reverse : {false, true})
        for (const auto dtype : {at::kFloat, at::kByte, at::kBFloat16}) {
          // Second expert rank, with each owned expert split across tp ranks.
          ExpertPartition partition(4, ParallelTopology(2 * tp, 2, 2), tp + rank);
          if (partition.tp_rank != rank || partition.tp_size != tp ||
              !at::equal(partition.mapping(at::kCPU), at::tensor({-1, -1, 0, 1}, at::kInt)))
            throw std::runtime_error("expert owner disagrees with dispatcher mapping");
          ModelWeights registry;
          registry.expert_params_mapping = FusedMoE::make_expert_params_mapping(
              "gate_proj", "down_proj", "up_proj", 4);
          auto gate = at::zeros({2, 16 / tp, 8}, at::TensorOptions().dtype(dtype));
          auto down = at::zeros({2, 8, 8 / tp}, at::TensorOptions().dtype(dtype));
          FusedMoE::register_expert_parameter(registry, "model.layers.0.mlp.experts.w13_weight",
                                             gate, partition.first, partition.tp_rank, partition.tp_size, reverse);
          FusedMoE::register_expert_parameter(registry, "model.layers.0.mlp.experts.w2_weight",
                                             down, partition.first, partition.tp_rank, partition.tp_size, reverse);
          auto source = at::arange(64).reshape({8, 8}).to(dtype);
          qwen4_exp_load_weights(registry, [&](auto&& visit) {
            for (int expert = 3; expert >= 0; --expert)
              for (const auto& projection : {"up_proj", "down_proj", "gate_proj"})
                visit("model.layers.0.mlp.experts." + std::to_string(expert) + "." + projection + ".weight",
                      [&] { return source; });
          });
          for (int expert = 0; expert < 2; ++expert) {
            auto expected = source.narrow(0, rank * (8 / tp), 8 / tp);
            if (!at::equal(gate[expert], at::cat({expected, expected}, 0)) ||
                !at::equal(down[expert], source.narrow(1, rank * (8 / tp), 8 / tp)))
              throw std::runtime_error("expert EP/TP partition mismatch");
          }
          ++cases;
        }
    for (bool reverse : {false, true}) {
      ModelWeights registry;
      registry.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", 1);
      auto values = at::zeros({1, 2});
      FusedMoE::register_expert_parameter(registry, "model.layers.0.mlp.experts.w13_weight_scale_2", values, 0, 0, 1, reverse);
      qwen4_exp_load_weights(registry, [&](auto&& visit) {
        visit("model.layers.0.mlp.experts.0.gate_proj.weight_scale_2", [] { return at::full({}, 3.f); });
        visit("model.layers.0.mlp.experts.0.up_proj.weight_scale_2", [] { return at::full({1}, 7.f); });
      });
      if (values[0][reverse ? 1 : 0].item<float>() != 3 || values[0][reverse ? 0 : 1].item<float>() != 7)
        throw std::runtime_error("gate/up scalar order mismatch");
      ++cases;
    }
    ModelWeights registry;
    registry.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", 1);
    auto values = at::zeros({1, 4, 2});
    FusedMoE::register_expert_parameter(registry, "model.layers.0.mlp.experts.w13_weight", values, 0);
    bool refused = false;
    try {
      deepseek_v4_load_non_expert_weights(registry, [&](auto&& visit) {
        visit("model.layers.0.mlp.experts.0.gate_proj.weight", [] { return at::ones({2, 2}); });
      });
    } catch (const std::runtime_error&) { refused = true; }
    if (!refused) throw std::runtime_error("incomplete expert stack accepted");
    std::cout << cases << " expert loader cases; incomplete stack rejected\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
  }
}
