#pragma once

#include "qvac_grid/layers/linear/linear.h"

#include <functional>
#include <map>
#include <set>
#include <stdexcept>

namespace qvac_grid {

struct ExpertParamsMapping {
  std::string param_name;
  std::string weight_name;
  std::int64_t expert_id;
  LoadedShardId shard_id;
};

// C++ counterpart of named_parameters(remove_duplicate=False). Layers register
// storage and loaders; only the model's load_weights visits checkpoint tensors.
class ModelWeights {
 public:
  void add(const std::string& name, Parameter& parameter) {
    if (!parameters.emplace(name_mapper(name), &parameter).second)
      throw std::invalid_argument("duplicate parameter: " + name);
  }
  void add(LinearBase& layer, const std::string& prefix) {
    for (const auto& name : layer.parameter_names()) {
      const auto full_name = name_mapper(prefix + "." + name);
      add(prefix + "." + name, layer.param(name));
      if (layer.param(name).has_initial_value) {
        optional.insert(full_name);
        continue;
      }
      if (dynamic_cast<QKVParallelLinear*>(&layer))
        required_shards[full_name] = {std::string("q"), std::string("k"), std::string("v")};
      else if (const auto* merged = dynamic_cast<MergedColumnParallelLinear*>(&layer))
        for (std::size_t i = 0; i < merged->output_sizes().size(); ++i)
          required_shards[full_name].push_back(static_cast<std::int64_t>(i));
      else if (const auto* repeated = dynamic_cast<MergedColumnParallelRepeatedLinear*>(&layer))
        for (std::size_t i = 0; i < repeated->output_partition_sizes().size(); ++i)
          required_shards[full_name].push_back(static_cast<std::int64_t>(i));
    }
    after_loading.push_back([&layer] { layer.process_weights_after_loading(); });
  }
  void add(ColumnParallelBatchedLinear& layer, const std::string& prefix) {
    add(prefix + ".weight", layer.weight());
    std::vector<LoadedShardId> shards;
    for (std::int64_t i = 0; i < layer.weight().data.size(0); ++i) shards.emplace_back(i);
    require_shards(prefix + ".weight", std::move(shards));
  }
  void add(const std::string& name, at::Tensor& tensor, WeightLoader loader = {},
           bool required = true) {
    auto parameter = std::make_unique<Parameter>(tensor);
    parameter->weight_loader = loader ? std::move(loader) :
        WeightLoader([](Parameter& param, const at::Tensor& source, const LoadedShardId&) {
          if (param.data.sizes() != source.sizes() &&
              !(param.data.numel() == 1 && source.numel() == 1))
            throw std::invalid_argument("checkpoint parameter shape mismatch");
          param.data.copy_(source.reshape(param.data.sizes()));
        });
    add(name, *parameter);
    owned.push_back(std::move(parameter));
    if (!required) optional.insert(name_mapper(name));
  }
  using ExpertLoader = std::function<void(Parameter&, const at::Tensor&,
                                           const std::string&, std::int64_t)>;
  std::vector<ExpertParamsMapping> expert_params_mapping;
  std::map<std::string, ExpertLoader> expert_weight_loaders;
  template<class GetTensor>
  bool load_expert(std::string name, GetTensor&& get_tensor,
                   std::set<std::string>& loaded) {
    for (const auto& mapping : expert_params_mapping) {
      const auto pos = name.find(mapping.weight_name);
      if (pos == std::string::npos) continue;
      name.replace(pos, mapping.weight_name.size(), mapping.param_name);
      name = name_mapper(std::move(name));
      const auto it = expert_weight_loaders.find(name);
      if (it == expert_weight_loaders.end()) return true;
      const auto& shard = std::get<std::string>(mapping.shard_id);
      it->second(*parameters.at(name), get_tensor(), shard, mapping.expert_id);
      note_loaded(name, std::to_string(mapping.expert_id) + ":" + shard);
      loaded.insert(name);
      return true;
    }
    return false;
  }
  void require_shards(const std::string& name, std::vector<LoadedShardId> shards) {
    const auto key = name_mapper(name);
    if (!parameters.contains(key))
      throw std::invalid_argument("shard contract has no parameter: " + name);
    required_shards[key] = std::move(shards);
  }
  void note_loaded(const std::string& name, const LoadedShardId& shard) {
    if (const auto* ids = std::get_if<std::vector<std::int64_t>>(&shard)) {
      for (const auto id : *ids) loaded_shards[name].insert(id);
    } else loaded_shards[name].insert(shard);
  }
  void finish(const std::set<std::string>& loaded) {
    for (const auto& [name, shards] : required_shards) {
      const auto& seen = loaded_shards[name];
      if (seen.contains(std::monostate{})) continue;
      for (const auto& shard : shards)
        if (!seen.contains(shard)) throw std::runtime_error("checkpoint has an incomplete stack: " + name);
    }
    for (const auto& [name, param] : parameters)
      if (!loaded.contains(name) && !optional.contains(name))
        throw std::runtime_error("checkpoint has no parameter: " + name);
    for (auto& callback : post_load_weights) callback();
    for (auto& callback : after_loading) callback();
  }
  std::function<std::string(std::string)> name_mapper = [](std::string name) { return name; };
  std::map<std::string, Parameter*> parameters;
  // The model's post-load steps, finished before the loader walks modules to
  // run quant_method.process_weights_after_loading.
  std::vector<std::function<void()>> post_load_weights;
  std::vector<std::function<void()>> after_loading;
 private:
  std::vector<std::unique_ptr<Parameter>> owned;
  std::set<std::string> optional;
  std::map<std::string, std::vector<LoadedShardId>> required_shards;
  std::map<std::string, std::set<LoadedShardId>> loaded_shards;
};

struct StackedParamsMapping {
  std::string param_name;
  std::string weight_name;
  LoadedShardId shard_id;
};
}  // namespace qvac_grid
