#pragma once

#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/layers/moe/shared_experts.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"

namespace qvac_grid {
// The loader evaluates shared-expert fusion with the mapped quantization config.
inline std::optional<std::string> glm5_next_shared_experts_fusion_disable_reason(
    const Glm5NextConfig& config, const ModelOptFp4Config* quant, int device_major) {
  const auto count = config.integer("n_shared_experts");
  if (!count) return "No shared experts are defined in the config.";
  if (count != 1) return "Shared experts fusion requires exactly one shared expert.";
  if (quant) {
    for (auto layer = config.integer("first_k_dense_replace");
         layer < config.integer("num_hidden_layers"); ++layer) {
      const auto prefix = "model.layers." + std::to_string(layer) + ".mlp";
      if (quant->is_layer_excluded(prefix + ".shared_experts") &&
          !quant->is_layer_excluded(prefix + ".experts"))
        return "ModelOpt FP4 keeps shared experts unquantized while routed experts are quantized.";
    }
  }
  if (device_major < 8) return "Shared experts fusion requires SM80 or newer GPUs.";
  return {};
}
}  // namespace qvac_grid
