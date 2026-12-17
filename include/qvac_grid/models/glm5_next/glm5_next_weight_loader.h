#pragma once

#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/model_loader/model_weights.h"
#include <map>
#include <utility>

namespace qvac_grid {

inline const WeightsMapper& glm5_next_hf_to_native_mapper() {
  static const WeightsMapper mapper{
      {{"model.visual", "visual"}},
      {{"model.language_model.", "model."}},
      {{".attn.qkv", ".attn.qkv_proj"}}};
  return mapper;
}

inline WeightsMapper glm5_next_nextn_hf_to_native_mapper(std::int64_t num_layers) {
  auto mapper = glm5_next_hf_to_native_mapper();
  for (const auto* root : {"model.language_model.layers.", "model.layers."}) {
    const auto prefix = std::string(root) + std::to_string(num_layers);
    for (const auto* module : {"eh_proj", "enorm", "hnorm"})
      mapper.orig_to_new_substr.emplace_back(prefix + "." + module, std::string("model.") + module);
    mapper.orig_to_new_substr.emplace_back(prefix, "model.decoder");
  }
  return mapper;
}

// Routed expert storage. With up_first, w13 weights and block scales load as
// [up; gate]; per-tensor scales stay [gate, up].
inline void glm5_next_register_routed_experts(ModelWeights& weights, const std::string& prefix,
    const std::vector<std::pair<std::string, at::Tensor*>>& tensors, std::int64_t rank,
    std::int64_t tp, bool up_first, std::int64_t first = 0) {
  for (const auto& [suffix, tensor] : tensors)
    FusedMoE::register_expert_parameter(weights, prefix + ".experts." + suffix, *tensor, first, rank, tp,
        up_first && (suffix == "w13_weight" || suffix == "w13_weight_scale" ||
                     suffix == "w13_weight_scale_inv"));
}

inline std::string glm5_next_parameter_name(std::string name) {
  const auto replace = [&](std::string_view from, std::string_view to) {
    for (auto pos = name.find(from); pos != std::string::npos; pos = name.find(from, pos + to.size()))
      name.replace(pos, from.size(), to);
  };
  replace("language_model.", "");
  replace("model.visual.", "visual.");
  if (name.find("visual") != std::string::npos) replace("attn.qkv.", "attn.qkv_proj.");
  return name;
}
inline const PackedModulesMapping& glm5_next_packed_modules_mapping() {
  static const PackedModulesMapping mapping{
      {"fused_qkv_a_proj_with_mqa", {"q_a_proj", "kv_a_proj_with_mqa"}},
      {"fused_qkvbfg_a_proj", {"q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"}},
      {"fused_bfg_a_proj", {"b_proj", "f_a_proj", "g_a_proj"}},
      {"fused_fg_b_proj", {"f_b_proj", "g_b_proj"}},
      {"qkv_proj", {"q_proj", "k_proj", "v_proj"}},
      {"qkv_conv1d", {"q_conv1d", "k_conv1d", "v_conv1d"}},
      {"gate_up_proj", {"gate_proj", "up_proj"}}};
  return mapping;
}
inline const std::vector<StackedParamsMapping>& glm5_next_stacked_params_mapping() {
  static const std::vector<StackedParamsMapping> mapping{
      {"gate_up_proj", "gate_proj", std::int64_t{0}},
      {"gate_up_proj", "up_proj", std::int64_t{1}},
      {".fused_qkvbfg_a_proj", ".q_proj", std::int64_t{0}},
      {".fused_qkvbfg_a_proj", ".k_proj", std::int64_t{1}},
      {".fused_qkvbfg_a_proj", ".v_proj", std::int64_t{2}},
      {".fused_qkvbfg_a_proj", ".b_proj", std::int64_t{3}},
      {".fused_qkvbfg_a_proj", ".f_a_proj", std::int64_t{4}},
      {".fused_qkvbfg_a_proj", ".g_a_proj", std::int64_t{5}},
      {".fused_fg_b_proj", ".f_b_proj", std::int64_t{0}},
      {".fused_fg_b_proj", ".g_b_proj", std::int64_t{1}},
      {".fused_bfg_a_proj", ".b_proj", std::int64_t{0}},
      {".fused_bfg_a_proj", ".f_a_proj", std::int64_t{1}},
      {".fused_bfg_a_proj", ".g_a_proj", std::int64_t{2}},
      {".qkv_proj", ".q_proj", std::string("q")},
      {".qkv_proj", ".k_proj", std::string("k")},
      {".qkv_proj", ".v_proj", std::string("v")},
      {".qkv_conv1d", ".q_conv1d", std::int64_t{0}},
      {".qkv_conv1d", ".k_conv1d", std::int64_t{1}},
      {".qkv_conv1d", ".v_conv1d", std::int64_t{2}}};
  return mapping;
}

// load_weights, including the checkpoint-local NEXTN block. Embedding/head
// are shared with the target by the worker, not read from the draft block.
// Parameter storage, TP slicing, expert mapping and
// postprocessing belong to the existing shared loaders/methods.
template<class Weights>
std::set<std::string> glm5_next_load_weights(ModelWeights& registry, Weights&& sources,
    std::int64_t num_layers, bool fuse_qkv_a = true,
    std::int64_t num_routed_experts = 0, std::int64_t num_fused_shared_experts = 0,
    bool is_nextn = false) {
  if (num_fused_shared_experts < 0 || (num_fused_shared_experts && num_routed_experts <= 0))
    throw std::invalid_argument("GLM shared-expert fusion requires the routed expert count");
  std::set<std::string> loaded;
  std::map<std::string, at::Tensor> cached;
  const auto scale_name = [&](std::string name) {
    if (!registry.parameters.contains(name) && name.ends_with("weight_scale") &&
        registry.parameters.contains(name + "_inv")) name += "_inv";
    return name;
  };
  const auto load = [&](const std::string& name, const at::Tensor& value, const LoadedShardId& shard) {
    auto& param = *registry.parameters.at(name);
    param.weight_loader(param, value, shard);
    registry.note_loaded(name, shard);
    loaded.insert(name);
  };
  sources([&](std::string name, auto&& get_tensor) {
    name = glm5_next_parameter_name(std::move(name));
    if (num_fused_shared_experts > 0) {
      const std::string shared = "mlp.shared_experts";
      if (const auto pos = name.find(shared); pos != std::string::npos)
        name.replace(pos, shared.size(), "mlp.experts." + std::to_string(num_routed_experts));
    }
    if (is_nextn) {
      // Restrict the iterator to this exact layer first, then map its decoder
      // and four non-decoder modules.
      const auto prefix = "model.layers." + std::to_string(num_layers);
      if (!name.starts_with(prefix + ".") || name.find("shared_head.head") != std::string::npos ||
          name.find("embed_tokens") != std::string::npos) return;
      bool decoder = true;
      for (const auto* module : {"shared_head.norm", "eh_proj", "enorm", "hnorm"})
        if (name.find(module) != std::string::npos) { decoder = false; break; }
      name.replace(0, prefix.size(), decoder ? "model.decoder" : "model");
    } else if (name.starts_with("model.layers.")) {
      const auto begin = std::string("model.layers.").size();
      const auto end = name.find('.', begin);
      if (std::stoll(name.substr(begin, end - begin)) >= num_layers) return;
    }
    if (name.find("rotary_emb.inv_freq") != std::string::npos || name.find("hc_head") != std::string::npos) return;
    if (name.find("mlp.experts") == std::string::npos) {
      for (const auto& mapping : glm5_next_stacked_params_mapping()) {
        const auto pos = name.find(mapping.weight_name);
        if (pos == std::string::npos) continue;
        auto candidate = name;
        candidate.replace(pos, mapping.weight_name.size(), mapping.param_name);
        candidate = scale_name(std::move(candidate));
        if (!registry.parameters.contains(candidate)) {
          // Unlike the conditional KDA stacks, GLM's gate/up mapping is
          // unconditional; an absent destination is skipped.
          if (mapping.param_name == "gate_up_proj") return;
          continue;
        }
        load(candidate, get_tensor(), mapping.shard_id);
        return;
      }
    }
    if (registry.load_expert(name, get_tensor, loaded)) return;
    if (fuse_qkv_a && (name.find("q_a_proj") != std::string::npos ||
                       name.find("kv_a_proj_with_mqa") != std::string::npos)) {
      const std::string q = "q_a_proj", kv = "kv_a_proj_with_mqa";
      const bool is_q = name.find(q) != std::string::npos;
      auto other = name;
      other.replace(other.find(is_q ? q : kv), (is_q ? q : kv).size(), is_q ? kv : q);
      cached[name] = get_tensor();
      if (cached.contains(other)) {
        auto target = name;
        target.replace(target.find(is_q ? q : kv), (is_q ? q : kv).size(), "fused_qkv_a_proj_with_mqa");
        target = scale_name(std::move(target));
        if (registry.parameters.contains(target))
          load(target, at::cat({cached.at(is_q ? name : other), cached.at(is_q ? other : name)}, 0), {});
        cached.erase(name);
        cached.erase(other);
      }
      return;
    }
    name = scale_name(std::move(name));
    if (!registry.parameters.contains(name)) return;
    auto tensor = get_tensor();
    if (name.ends_with(".A_log") && tensor.dim() == 1) tensor = tensor.view({1, 1, -1, 1});
    load(name, tensor, {});
  });
  registry.finish(loaded);
  return loaded;
}
inline void glm5_next_load_checkpoint(ModelWeights& registry, TorchCheckpoint& checkpoint,
    std::int64_t num_layers, bool fuse_qkv_a = true,
    std::int64_t num_routed_experts = 0, std::int64_t num_fused_shared_experts = 0,
    bool is_nextn = false) {
  glm5_next_load_weights(registry, [&](auto&& visit) {
    for (const auto& name : checkpoint.tensor_names()) visit(name, [&] { return checkpoint.view(name); });
  }, num_layers, fuse_qkv_a, num_routed_experts, num_fused_shared_experts, is_nextn);
}

}  // namespace qvac_grid
