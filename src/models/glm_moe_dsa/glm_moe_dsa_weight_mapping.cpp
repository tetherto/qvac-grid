#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_weight_mapping.h"

#include <array>
#include <stdexcept>

namespace qvac_grid {
namespace {
bool contains(std::string_view s, std::string_view part) { return s.find(part) != std::string_view::npos; }
void replace_first(std::string& s, std::string_view from, std::string_view to) {
  if (const auto pos = s.find(from); pos != std::string::npos) s.replace(pos, from.size(), to);
}
// The checkpoint layer index of model.layers.<L>.*, or -1.
std::int64_t layer_of(std::string_view name) {
  constexpr std::string_view prefix = "model.layers.";
  if (!name.starts_with(prefix)) return -1;
  const auto begin = prefix.size();
  const auto end = name.find('.', begin);
  if (end == std::string_view::npos || end == begin) return -1;
  std::int64_t value = 0;
  for (auto i = begin; i < end; ++i) {
    if (name[i] < '0' || name[i] > '9') return -1;
    value = value * 10 + (name[i] - '0');
  }
  return value;
}
GlmMoeDsaWeightRoute skip(std::string reason) {
  GlmMoeDsaWeightRoute route;
  route.reason = std::move(reason);
  return route;
}
}  // namespace

GlmMoeDsaWeightRoute glm_moe_dsa_weight_route(std::string_view checkpoint_name,
                                             const GlmMoeDsaMappingOptions& options) {
  using Kind = GlmMoeDsaWeightRoute::Kind;
  if (options.num_hidden_layers <= 0 || options.n_routed_experts <= 0 ||
      options.num_fused_shared_experts < 0 || options.num_fused_shared_experts > 1)
    throw std::invalid_argument("GlmMoeDsa weight mapping requires the layer/expert geometry");
  std::string name(checkpoint_name);
  // do_load_weights: fused shared experts become the last expert slot,
  // before the NEXTN rename.
  if (options.num_fused_shared_experts > 0 && contains(name, "mlp.shared_experts"))
    replace_first(name, "mlp.shared_experts", "mlp.experts." + std::to_string(options.n_routed_experts));
  const auto layer = layer_of(name);
  if (options.nextn) {
    const auto prefix = "model.layers." + std::to_string(options.num_hidden_layers);
    if (!name.starts_with(prefix + ".")) return skip("target tensor (not the NEXTN layer)");
    if (contains(name, "shared_head.head") || contains(name, "embed_tokens"))
      return skip("NEXTN shares the target's embedding and head");
    bool spec = false;
    for (const auto* module : {"shared_head.norm", "eh_proj", "enorm", "hnorm"})
      if (contains(name, module)) spec = true;
    name.replace(0, prefix.size(), spec ? "model" : "model.decoder");
  } else if (layer >= options.num_hidden_layers) {
    return skip("NEXTN layer (loaded by the draft model)");
  }
  if (contains(name, "rotary_emb.inv_freq")) return skip("rotary inv_freq is derived");

  // wk and weights_proj load into one fused BF16 linear.
  if (contains(name, ".indexer.wk.") || contains(name, ".indexer.weights_proj.")) {
    GlmMoeDsaWeightRoute route;
    route.kind = Kind::FusedIndexerWk;
    route.parameter = name.substr(0, name.rfind(".indexer.")) + ".indexer.wk_weights_proj.weight";
    if (contains(name, ".indexer.weights_proj.")) {
      if (!name.ends_with(".weight"))
        throw std::invalid_argument("GlmMoeDsa: quantized indexer weights_proj is not implemented: " + name);
      route.part = "weights_proj";
    } else {
      route.part = name.ends_with(".weight_scale_inv") ? "wk_scale" : "wk";
    }
    return route;
  }
  // stacked_params_mapping; routed experts fall through to the expert map.
  if (!contains(name, "mlp.experts.")) {
    for (const auto& [weight, shard] : std::array<std::pair<std::string_view, std::int64_t>, 2>{
             std::pair<std::string_view, std::int64_t>{"gate_proj", 0}, {"up_proj", 1}}) {
      if (!contains(name, weight)) continue;
      GlmMoeDsaWeightRoute route;
      route.kind = Kind::Stacked;
      route.shard = shard;
      route.parameter = name;
      replace_first(route.parameter, weight, "gate_up_proj");
      return route;
    }
  }
  // FusedMoE.make_expert_params_mapping over n_routed + fused shared.
  if (const auto pos = name.find("mlp.experts."); pos != std::string::npos) {
    const auto begin = pos + std::string_view("mlp.experts.").size();
    const auto end = name.find('.', begin);
    if (end == std::string::npos) throw std::invalid_argument("GlmMoeDsa: malformed expert tensor " + name);
    const auto expert = std::stoll(name.substr(begin, end - begin));
    if (expert < 0 || expert >= options.n_routed_experts + options.num_fused_shared_experts)
      throw std::invalid_argument("GlmMoeDsa: expert id outside the routed/shared range: " + name);
    const auto projection = name.substr(end + 1, name.find('.', end + 1) - end - 1);
    GlmMoeDsaWeightRoute route;
    route.kind = Kind::Expert;
    route.expert = expert;
    if (projection == "gate_proj") route.expert_shard = "w1";
    else if (projection == "up_proj") route.expert_shard = "w3";
    else if (projection == "down_proj") route.expert_shard = "w2";
    else throw std::invalid_argument("GlmMoeDsa: unknown expert projection " + name);
    const auto suffix = name.substr(name.find('.', end + 1) + 1);  // weight | weight_scale_inv
    route.parameter = name.substr(0, pos) + "mlp.experts." +
        (route.expert_shard == "w2" ? "w2_" : "w13_") + suffix;
    return route;
  }
  // fuse_qkv_a_proj (q_lora_rank is set).
  if (contains(name, "q_a_proj") || contains(name, "kv_a_proj_with_mqa")) {
    GlmMoeDsaWeightRoute route;
    route.kind = Kind::FusedQkvA;
    const bool q = contains(name, "q_a_proj");
    route.part = q ? "q" : "kv";
    route.parameter = name;
    replace_first(route.parameter, q ? "q_a_proj" : "kv_a_proj_with_mqa", "fused_qkv_a_proj_with_mqa");
    return route;
  }
  GlmMoeDsaWeightRoute route;
  route.kind = Kind::Direct;
  route.parameter = std::move(name);
  return route;
}

}  // namespace qvac_grid
