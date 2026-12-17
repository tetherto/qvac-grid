#pragma once

#include "qvac_grid/model_loader/model_weights.h"
#include <iostream>

namespace qvac_grid {


inline std::string qwen3_5_parameter_name(std::string name, bool mtp = false) {
  const auto replace = [&](const std::string& from, const std::string& to) {
    for (auto pos = name.find(from); pos != std::string::npos; pos = name.find(from, pos + to.size()))
      name.replace(pos, from.size(), to);
  };
  replace("model.language_model.", "model.");
  replace(".self_attn.", ".");
  if (mtp && name.starts_with("mtp.")) {
    name.replace(0, 4, "model.");
    replace("model.fc", "fc");
    replace("model.pre_fc", "pre_fc");
  }
  return name;
}

inline const std::vector<StackedParamsMapping>& qwen3_5_stacked_params_mapping() {
  static const std::vector<StackedParamsMapping> mapping{
      {"qkv_proj", "q_proj", std::string("q")},
      {"qkv_proj", "k_proj", std::string("k")},
      {"qkv_proj", "v_proj", std::string("v")},
      {"gate_up_proj", "gate_proj", std::int64_t{0}},
      {"gate_up_proj", "up_proj", std::int64_t{1}},
      {"in_proj_qkvz.", "in_proj_qkv.", std::vector<std::int64_t>{0, 1, 2}},
      {"in_proj_qkvz.", "in_proj_z.", std::int64_t{3}},
      {"in_proj_ba.", "in_proj_b.", std::int64_t{0}},
      {"in_proj_ba.", "in_proj_a.", std::int64_t{1}},
  };
  return mapping;
}

// Lazy iterable: visit(name, get_tensor) avoids mapping unrelated target/MTP
// tensors. Synthetic differentials use the same path with CPU tensors.
template <class Weights>
std::set<std::string> qwen3_5_load_weights(ModelWeights& params_dict, Weights&& weights,
                                         bool mtp = false) {
  std::set<std::string> loaded_params;
  weights([&](std::string name, auto&& get_tensor) {
    if (name.find("rotary_emb.inv_freq") != std::string::npos ||
        name.find("visual") != std::string::npos ||
        (name.find("mtp") != std::string::npos) != mtp) return;
    // QWEN3_5_KV_SCALE_MAPPER runs before removing self_attn.
    for (const auto& projection : {std::string("k"), std::string("v")}) {
      for (const auto& from : {".self_attn." + projection + "_proj." + projection + "_scale",
                               ".self_attn." + projection + "_scale"}) {
        if (const auto pos = name.find(from); pos != std::string::npos)
          name.replace(pos, from.size(), ".attn." + projection + "_scale");
      }
    }
    name = qwen3_5_parameter_name(std::move(name), mtp);
    if (params_dict.load_expert(name, get_tensor, loaded_params)) return;
    LoadedShardId shard_id;
    if (name.find("mlp.experts") == std::string::npos) {
      for (const auto& mapping : qwen3_5_stacked_params_mapping()) {
        if (mtp && mapping.param_name.starts_with("in_proj_")) continue;
        const auto pos = name.find(mapping.weight_name);
        if (pos == std::string::npos) continue;
        auto mapped = name;
        mapped.replace(pos, mapping.weight_name.size(), mapping.param_name);
        if (!params_dict.parameters.contains(mapped)) continue;
        name = std::move(mapped);
        shard_id = mapping.shard_id;
        break;
      }
    }
    const auto it = params_dict.parameters.find(name);
    if (it == params_dict.parameters.end()) {
      if (!name.ends_with(".bias"))
        std::cerr << "Warning: Parameter " << name << " not found in params_dict\n";
      return;
    }
    auto& param = *it->second;
    param.weight_loader(param, get_tensor(), shard_id);
    params_dict.note_loaded(name, shard_id);
    loaded_params.insert(name);
  });
  params_dict.finish(loaded_params);
  return loaded_params;
}

inline void qwen3_5_load_checkpoint(ModelWeights& parameters, TorchCheckpoint& checkpoint,
                                   bool mtp = false) {
  qwen3_5_load_weights(parameters, [&](auto&& visit) {
    for (const auto& name : checkpoint.tensor_names())
      visit(name, [&] { return checkpoint.view(name); });
  }, mtp);
}

}  // namespace qvac_grid
