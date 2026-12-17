#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include <iostream>

using namespace qvac_grid;

int main() {
  try {
    // Rank 3 owns experts 2 and 3 and the second intermediate shard.
    DeepseekV41ExpertWeights weights(4, 256, 256, 3, 4, at::kCPU, 2, true);
    ModelWeights model;
    std::map<std::string, DeepseekV41ExpertLoader> loaders;
    std::unordered_set<std::string> names;
    weights.bind(model, "model.layers.0.mlp.experts", loaders);
    for (const auto& [name, _] : loaders) names.insert(name);
    for (const auto& [name, loader] : loaders) {
      auto& data = model.parameters.at(name)->data;
      const bool down = name.find(".w2_") != std::string::npos;
      const bool scalar = data.dim() < 3;
      const auto cols = name.ends_with("_weight") ? 128 : 16;
      for (int expert=0; expert<4; ++expert) {
        for (const auto* shard : {"w1", "w2", "w3"}) {
          if (down != (std::string_view(shard) == "w2")) continue;
          const auto suffix = name.substr(name.rfind(down ? ".w2_" : ".w13_") + (down ? 4 : 5));
          const auto source_name = "layers.0.ffn.experts." + std::to_string(expert) + "." + shard + "." + suffix;
          const auto route = deepseek_v41_weight_route(source_name,1,4,false,names);
          if (route.skip || route.parameter != name || route.expert != expert || route.shard != shard)
            throw std::runtime_error("incorrect checkpoint mapping for " + source_name);
          const auto value = 2 * expert + (std::string_view(shard) == "w3");
          at::Tensor source;
          if (scalar) source = at::scalar_tensor(value, at::kFloat);
          else {
            auto values = at::zeros({256, cols}, at::kByte);
            const auto dim = down ? 1 : 0;
            const auto width = values.size(dim) / 2;
            values.narrow(dim,width,width).fill_(value);
            source = values.to(data.scalar_type());
          }
          loader(*model.parameters.at(name), source, shard, expert);
          if (expert < 2) continue;
          auto piece = data.select(0, expert-2);
          if (!down) {
            const auto half = piece.size(0) / 2;
            piece = piece.narrow(0, std::string_view(shard) == "w3" ? half : 0, half);
          }
          if (!piece.to(at::kFloat).eq(value).all().item<bool>())
            throw std::runtime_error("incorrect expert partition for " + source_name);
        }
      }
    }
    if (loaders.size() != 8 || weights.s13.sizes() != at::IntArrayRef{2,256,16} ||
        weights.s2.sizes() != at::IntArrayRef{2,256,8})
      throw std::runtime_error("incorrect NVFP4 scale layout");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
