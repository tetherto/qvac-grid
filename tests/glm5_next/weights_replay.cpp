#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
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
void check(bool ok, const char* why) { if (!ok) throw std::runtime_error(why); }
void replay(int rank) {
  ModelWeights weights;
  std::map<std::string, at::Tensor> sources;
  auto source = [&](const std::string& name, std::vector<std::int64_t> shape, at::ScalarType dtype = at::kFloat) {
    auto n = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
    int offset = 0;
    for (unsigned char c : name) offset += c;
    sources["model.language_model." + name] = (at::arange(n, at::kFloat).remainder(17) + offset % 23).reshape(shape).to(dtype);
  };
  const std::string kda = "model.layers.0.self_attn.", dsa = "model.layers.3.self_attn.";
  LinearOptions opts{.bias = false, .params_dtype = at::kFloat, .tp_group = {rank, 4}};
  MergedColumnParallelRepeatedLinear repeated(8, {16, 16, 16, 4}, {4, 4}, opts);
  ColumnParallelBatchedLinear batched(2, 4, 16, at::kFloat, {rank, 4});
  weights.add(repeated, kda + "fused_qkvbfg_a_proj");
  weights.add(batched, kda + "fused_fg_b_proj");
  for (const auto* name : {"q_proj", "k_proj", "v_proj"}) source("layers.0.self_attn." + std::string(name) + ".weight", {16, 8});
  for (const auto* name : {"b_proj", "f_a_proj", "g_a_proj"}) source("layers.0.self_attn." + std::string(name) + ".weight", {4, 8});
  for (const auto* name : {"f_b_proj", "g_b_proj"}) source("layers.0.self_attn." + std::string(name) + ".weight", {16, 4});
  MergedColumnParallelLinear conv(4, {16, 16, 16}, opts);
  conv.param("weight").data = conv.param("weight").data.unsqueeze(1);
  weights.add(conv, kda + "qkv_conv1d");
  for (const auto* name : {"q_conv1d", "k_conv1d", "v_conv1d"}) source("layers.0.self_attn." + std::string(name) + ".weight", {16, 1, 4});
  auto a = at::empty({1, 1, 1, 1});
  weights.add(kda + "A_log", a, [rank](Parameter& p, const at::Tensor& t, const LoadedShardId&) {
    p.data.copy_(t.narrow(2, rank, 1));
  });
  source("layers.0.self_attn.A_log", {4});
  LinearOptions replicated_opts{.bias = false, .params_dtype = at::kFloat};
  ReplicatedLinear mla(8, 8, replicated_opts);
  weights.add(mla, dsa + "fused_qkv_a_proj_with_mqa");
  source("layers.3.self_attn.q_a_proj.weight", {6, 8});
  source("layers.3.self_attn.kv_a_proj_with_mqa.weight", {2, 8});

  ModelOptFp4Config quant(true, {}, 16, {}, glm5_next_packed_modules_mapping());
  opts.quant_config = &quant;
  MergedColumnParallelLinear dense(32, {32, 32}, opts);
  weights.add(dense, "model.layers.0.mlp.gate_up_proj");
  // This differential stops at checkpoint-layout storage. Marlin processing
  // is a separate GPU test; it must not try to execute CUTLASS on the CPU.
  weights.after_loading.clear();
  for (const auto* projection : {"gate_proj", "up_proj"}) {
    const auto prefix = "layers.0.mlp." + std::string(projection) + ".";
    source(prefix + "weight", {32, 16}, at::kByte);
    source(prefix + "weight_scale", {32, 2}, at::kFloat8_e4m3fn);
    source(prefix + "weight_scale_2", {1});
    source(prefix + "input_scale", {1});
  }
  // Exclusions are resolved through the shared ModelOpt config, including
  // packed source shards and the language_model alias.
  ModelOptFp4Config excluded(true, {}, 16, {"model.layers.0.self_attn*"}, glm5_next_packed_modules_mapping());
  opts.quant_config = &excluded;
  opts.prefix = kda + "fused_qkvbfg_a_proj";
  ColumnParallelLinear unquantized(8, 16, opts);
  check(unquantized.quant_method().name() == "UnquantizedLinearMethod", "GLM exclusion mismatch");

  auto norm = at::empty({8});
  weights.add("model.layers.0.hc_attn_fn", norm);
  source("layers.0.hc_attn_fn", {8});
  auto visual = at::empty({8, 8});
  weights.add("visual.blocks.0.attn.qkv_proj.weight", visual);
  sources["model.visual.blocks.0.attn.qkv.weight"] = at::arange(64, at::kFloat).reshape({8, 8});

  weights.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", 2);
  auto w13 = at::empty({2, 8, 16}, at::kByte), w2 = at::empty({2, 32, 2}, at::kByte);
  FusedMoE::register_expert_parameter(weights, "model.layers.3.mlp.experts.w13_weight", w13, 0, rank, 4);
  FusedMoE::register_expert_parameter(weights, "model.layers.3.mlp.experts.w2_weight", w2, 0, rank, 4);
  for (int e = 0; e < 2; ++e) {
    for (const auto* p : {"gate_proj", "up_proj"}) source("layers.3.mlp.experts." + std::to_string(e) + "." + p + ".weight", {16, 16}, at::kByte);
    source("layers.3.mlp.experts." + std::to_string(e) + ".down_proj.weight", {32, 8}, at::kByte);
  }
  bool unrelated_read = false;
  glm5_next_load_weights(weights, [&](auto&& visit) {
    // Deliberately load the KV side and packed shards in reverse order.
    for (auto i = sources.rbegin(); i != sources.rend(); ++i) visit(i->first, [&] { return i->second; });
    for (const auto* name : {"model.language_model.layers.4.self_attn.q_a_proj.weight", "model.layers.0.self_attn.rotary_emb.inv_freq", "model.hc_head.weight"})
      visit(name, [&] { unrelated_read = true; return at::Tensor(); });
  }, 4);
  check(!unrelated_read, "target loader materialized skipped tensors");
  for (const auto& [name, p] : weights.parameters) std::cout << rank << ' ' << name << ' ' << hash(p->data) << '\n';
  auto x = at::arange(24, at::kFloat).reshape({3, 8});
  std::cout << rank << " repeated.forward " << hash(repeated.forward(x)) << '\n';
  auto bx = at::arange(24, at::kFloat).reshape({2, 3, 4});
  std::cout << rank << " batched.forward " << hash(batched.forward(bx)) << '\n';
  ModelWeights fused;
  fused.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", 3);
  auto f13 = at::empty({3, 8, 16}, at::kByte), f2 = at::empty({3, 32, 2}, at::kByte);
  FusedMoE::register_expert_parameter(fused, "model.layers.3.mlp.experts.w13_weight", f13, 0, rank, 4);
  FusedMoE::register_expert_parameter(fused, "model.layers.3.mlp.experts.w2_weight", f2, 0, rank, 4);
  for (const auto* p : {"gate_proj", "up_proj"}) source("layers.3.mlp.shared_experts." + std::string(p) + ".weight", {16, 16}, at::kByte);
  source("layers.3.mlp.shared_experts.down_proj.weight", {32, 8}, at::kByte);
  glm5_next_load_weights(fused, [&](auto&& visit) {
    for (const auto& [name, value] : sources)
      if (name.find("layers.3.mlp.experts.") != std::string::npos || name.find("layers.3.mlp.shared_experts.") != std::string::npos)
        visit(name, [&] { return value; });
  }, 4, true, 2, 1);
  std::cout << rank << " fused_shared.w13 " << hash(f13) << '\n';
  std::cout << rank << " fused_shared.w2 " << hash(f2) << '\n';
  // Missing a stack member must fail before any post-load kernel runs.
  ModelWeights incomplete;
  MergedColumnParallelRepeatedLinear missing(8, {16}, {4}, replicated_opts);
  incomplete.add(missing, kda + "fused_bfg_a_proj");
  bool rejected = false;
  try { glm5_next_load_weights(incomplete, [&](auto&& visit) {
    visit("model.layers.0.self_attn.b_proj.weight", [&] { return at::zeros({16, 8}); });
  }, 4); } catch (const std::runtime_error&) { rejected = true; }
  check(rejected, "incomplete repeated stack accepted");
}
}
int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--mapping") {
      for (const auto& m : glm5_next_stacked_params_mapping()) {
        std::cout << m.param_name << ' ' << m.weight_name << ' ';
        if (const auto* i = std::get_if<std::int64_t>(&m.shard_id)) std::cout << *i;
        if (const auto* s = std::get_if<std::string>(&m.shard_id)) std::cout << *s;
        std::cout << '\n';
      }
    } else for (int rank = 0; rank < 4; ++rank) replay(rank);
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
