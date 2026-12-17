#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_schema.h"

#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY\n";
      return 2;
    }
    const auto config =
        qvac_grid::DeepseekV4ModelConfig::from_model_directory(argv[1]);
    const auto schema =
        qvac_grid::DeepseekV4WeightSchema::from_model_directory(argv[1]);
    schema.validate(config, argv[1]);
    const bool exact = schema.tensor_count() == 72317 &&
                       schema.shard_files().size() == 48 &&
        qvac_grid::DeepseekV4WeightSchema::remap_target_weight_name(
            "layers.0.attn.wq_b.scale") ==
            "model.layers.0.self_attn.wq_b.weight_scale_inv" &&
        qvac_grid::DeepseekV4WeightSchema::remap_target_weight_name(
            "layers.3.ffn.experts.7.w1.weight") ==
            "model.layers.3.mlp.experts.7.gate_proj.weight" &&
        qvac_grid::DeepseekV4WeightSchema::remap_dspark_weight_name(
            "mtp.2.attn.wo_a.scale") ==
            std::optional<std::string>(
                "stages.2.self_attn.wo_a.weight_scale_inv") &&
        qvac_grid::DeepseekV4WeightSchema::remap_dspark_weight_name(
            "layers.0.attn.wq_a.weight") == std::nullopt;
    std::cout << "component=deepseek_v4_weight_schema\n"
              << "tensor_count=" << schema.tensor_count() << "\n"
              << "shard_count=" << schema.shard_files().size() << "\n"
              << "bundled_dspark=true\n";
    return exact ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << "deepseek_v4_weight_schema_smoke: FAIL: " << error.what()
              << '\n';
    return 1;
  }
}
