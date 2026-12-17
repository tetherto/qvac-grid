#pragma once
#include "qvac_grid/model_loader/model_weights.h"

namespace qvac_grid {
// The stacked parameter mapping of DeepSeek V4 checkpoints.
inline const std::vector<StackedParamsMapping>& deepseek_v4_stacked_params_mapping() {
  static const std::vector<StackedParamsMapping> mapping{
      {"gate_up_proj", "gate_proj", std::int64_t{0}},
      {"gate_up_proj", "up_proj", std::int64_t{1}},
  };
  return mapping;
}

// Expert mappings dispatch before the dense stacked mappings.
// Compressor loading uses a paired, order-independent cache.
template<class Weights>
std::set<std::string> deepseek_v4_load_non_expert_weights(
    ModelWeights& params_dict, Weights&& weights) {
  std::set<std::string> loaded;
  std::map<std::string, std::pair<bool, at::Tensor>> compressors;
  weights([&](std::string name, auto&& get_tensor) {
    if (params_dict.load_expert(name, get_tensor, loaded)) return;
    if (name.find(".experts.") != std::string::npos)
      throw std::invalid_argument("expert weight passed to non-expert loader: " + name);
    LoadedShardId shard;
    for (const auto& mapping : deepseek_v4_stacked_params_mapping()) {
      auto pos = name.find(mapping.weight_name);
      if (pos == std::string::npos) continue;
      name.replace(pos, mapping.weight_name.size(), mapping.param_name);
      shard = mapping.shard_id;
      break;
    }
    if (name.ends_with(".compressor.wkv.weight") || name.ends_with(".compressor.wgate.weight")) {
      const bool kv = name.ends_with(".wkv.weight");
      name.replace(name.rfind(kv ? ".wkv.weight" : ".wgate.weight"),
                   std::string::npos, ".wkv_gate.weight");
      auto it = compressors.find(name);
      if (it == compressors.end()) {
        compressors.emplace(name, std::make_pair(kv, get_tensor().clone()));
        return;
      }
      if (it->second.first == kv) throw std::runtime_error("duplicate compressor half: " + name);
      auto current = get_tensor();
      auto fused = kv ? at::cat({current, it->second.second}, 0)
                      : at::cat({it->second.second, current}, 0);
      auto& param = *params_dict.parameters.at(name);
      param.weight_loader(param, fused, {});
      compressors.erase(it);
    } else {
      auto& param = *params_dict.parameters.at(name);
      param.weight_loader(param, get_tensor(), shard);
    }
    params_dict.note_loaded(name, shard);
    loaded.insert(name);
  });
  if (!compressors.empty()) throw std::runtime_error("incomplete compressor weight pair");
  params_dict.finish(loaded);
  return loaded;
}
}  // namespace qvac_grid
