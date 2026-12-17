#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include <iostream>
#include <numeric>

using namespace qvac_grid;
namespace {
std::uint64_t hash(const at::Tensor& tensor) {
  auto t = tensor.contiguous();
  auto* p = static_cast<const unsigned char*>(t.const_data_ptr());
  std::uint64_t h = 14695981039346656037ULL;
  for (std::int64_t i = 0; i < t.numel() * t.element_size(); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}
void replay(int tp, int rank, bool alias, bool fused_shared, bool fused_a, bool reverse) {
  constexpr std::int64_t layers = 12, hidden = 8, intermediate = 16, experts = 2;
  ModelWeights weights;
  std::map<std::string, at::Tensor> sources;
  const auto source = [&](const std::string& suffix, std::vector<std::int64_t> shape,
                          at::ScalarType dtype = at::kBFloat16) {
    auto n = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
    auto name = std::string(alias ? "model.language_model.layers." : "model.layers.") +
        std::to_string(layers) + "." + suffix;
    int offset = 0;
    for (unsigned char c : suffix) offset += c;
    sources[name] = (at::arange(n, at::kFloat).remainder(17) + offset % 23).reshape(shape).to(dtype);
  };
  LinearOptions options{.bias = false, .params_dtype = at::kBFloat16, .tp_group = {rank, tp}};
  std::vector<std::unique_ptr<LinearBase>> linears;
  const auto add = [&](std::unique_ptr<LinearBase> layer, const std::string& name) {
    weights.add(*layer, name); linears.push_back(std::move(layer));
  };
  add(std::make_unique<ReplicatedLinear>(2 * hidden, hidden, options), "model.eh_proj");
  source("eh_proj.weight", {hidden, 2 * hidden});
  std::vector<at::Tensor> tensors;
  for (const auto* name : {"enorm", "hnorm", "shared_head.norm", "decoder.input_layernorm", "decoder.post_attention_layernorm"}) {
    tensors.push_back(at::empty({hidden}, at::kBFloat16));
    weights.add("model." + std::string(name) + ".weight", tensors.back());
    auto suffix = std::string(name);
    if (suffix.starts_with("decoder.")) suffix.erase(0, 8);
    source(suffix + ".weight", {hidden});
  }
  const std::string attention = "model.decoder.self_attn.";
  if (fused_a) add(std::make_unique<ReplicatedLinear>(hidden, 8, options), attention + "fused_qkv_a_proj_with_mqa");
  else {
    add(std::make_unique<ReplicatedLinear>(hidden, 6, options), attention + "q_a_proj");
    add(std::make_unique<ReplicatedLinear>(hidden, 2, options), attention + "kv_a_proj_with_mqa");
  }
  source("self_attn.q_a_proj.weight", {6, hidden});
  source("self_attn.kv_a_proj_with_mqa.weight", {2, hidden});
  add(std::make_unique<ColumnParallelLinear>(6, 16, options), attention + "q_b_proj");
  add(std::make_unique<ColumnParallelLinear>(2, 32, options), attention + "kv_b_proj");
  add(std::make_unique<RowParallelLinear>(16, hidden, options, true, false), attention + "o_proj");
  source("self_attn.q_b_proj.weight", {16, 6}); source("self_attn.kv_b_proj.weight", {32, 2});
  source("self_attn.o_proj.weight", {hidden, 16});
  if (!fused_shared) {
    add(std::make_unique<MergedColumnParallelLinear>(hidden, std::vector<std::int64_t>{intermediate, intermediate}, options), "model.decoder.mlp.shared_experts.gate_up_proj");
    add(std::make_unique<RowParallelLinear>(intermediate, hidden, options, true, false), "model.decoder.mlp.shared_experts.down_proj");
  }
  for (const auto* p : {"gate_proj", "up_proj"}) source("mlp.shared_experts." + std::string(p) + ".weight", {intermediate, hidden});
  source("mlp.shared_experts.down_proj.weight", {hidden, intermediate});
  weights.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", experts + fused_shared);
  auto w13 = at::empty({experts + fused_shared, 2 * intermediate / tp, hidden}, at::kBFloat16);
  auto w2 = at::empty({experts + fused_shared, hidden, intermediate / tp}, at::kBFloat16);
  FusedMoE::register_expert_parameter(weights, "model.decoder.mlp.experts.w13_weight", w13, 0, rank, tp);
  FusedMoE::register_expert_parameter(weights, "model.decoder.mlp.experts.w2_weight", w2, 0, rank, tp);
  for (int e = 0; e < experts; ++e) {
    for (const auto* p : {"gate_proj", "up_proj"}) source("mlp.experts." + std::to_string(e) + "." + p + ".weight", {intermediate, hidden});
    source("mlp.experts." + std::to_string(e) + ".down_proj.weight", {hidden, intermediate});
  }
  bool skipped_read = false;
  glm5_next_load_weights(weights, [&](auto&& visit) {
    if (reverse) for (auto i = sources.rbegin(); i != sources.rend(); ++i) visit(i->first, [&] { return i->second; });
    else for (const auto& [name, tensor] : sources) visit(name, [&] { return tensor; });
    for (const auto* name : {"model.layers.1.eh_proj.weight", "model.layers.120.eh_proj.weight",
        "model.layers.13.eh_proj.weight", "model.embed_tokens.weight", "lm_head.weight",
        "model.visual.weight", "model.layers.12.embed_tokens.weight", "model.layers.12.shared_head.head.weight",
        "model.layers.12.self_attn.rotary_emb.inv_freq", "model.layers.12.hc_head.weight"})
      visit(name, [&] { skipped_read = true; return at::Tensor(); });
  }, layers, fused_a, experts, fused_shared, true);
  if (skipped_read) throw std::runtime_error("NEXTN loader materialized an excluded tensor");
  for (const auto& [name, p] : weights.parameters)
    std::cout << tp << ' ' << rank << ' ' << alias << ' ' << fused_shared << ' ' << fused_a << ' ' << reverse << ' ' << name << ' ' << hash(p->data) << '\n';
}
}
int main() {
  try {
    for (int tp : {1, 2, 4}) for (int rank = 0; rank < tp; ++rank)
      for (bool alias : {false, true}) for (bool shared : {false, true})
        for (bool fused_a : {false, true}) for (bool reverse : {false, true})
          replay(tp, rank, alias, shared, fused_a, reverse);
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
