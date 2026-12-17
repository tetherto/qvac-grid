#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include <iostream>
#include <numeric>

using namespace qvac_grid;
namespace {
at::ScalarType dtype(const std::string& name) {
  if (name == "BF16") return at::kBFloat16;
  if (name == "F32") return at::kFloat;
  if (name == "U8") return at::kByte;
  if (name == "F8_E4M3") return at::kFloat8_e4m3fn;
  throw std::runtime_error("unsupported fixture dtype " + name);
}
std::uint64_t hash(const at::Tensor& tensor) {
  auto t = tensor.contiguous();
  auto* p = static_cast<const unsigned char*>(t.const_data_ptr());
  std::uint64_t h = 14695981039346656037ULL;
  for (std::int64_t i = 0; i < t.numel() * t.element_size(); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}
void replay(const std::filesystem::path& model, int rank, bool up_first) {
  const auto config = Glm5NextConfig::from_model_directory(model);
  config.validate_tensor_parallel_size(4);
  TorchCheckpoint checkpoint(model);
  auto quant = get_quant_config(model, glm5_next_packed_modules_mapping(), &glm5_next_hf_to_native_mapper());
  ModelWeights weights;
  std::set<std::string> names;
  const auto original = [](const std::string& name) {
    if (name.starts_with("model.")) return std::string("model.language_model.") + name.substr(6);
    return name;
  };
  auto add_sources = [&](const std::string& module) {
    for (const auto& suffix : {"weight", "weight_scale", "weight_scale_2", "input_scale"})
      if (checkpoint.contains(original(module + "." + suffix))) names.insert(original(module + "." + suffix));
  };
  const auto kda = "model.layers." + std::to_string(config.linear_layer_ids().front()) + ".self_attn.";
  const auto dsa = "model.layers." + std::to_string(config.full_attention_layer_ids().front()) + ".self_attn.";
  const auto hidden = config.integer("hidden_size");
  const auto& linear = config.text_config().object().at("linear_attn_config").object();
  const auto heads = linear.at("num_heads").integer(), hd = linear.at("head_dim").integer();
  const auto projection = heads * hd, conv_size = linear.at("short_conv_kernel_size").integer();
  const auto* modelopt = dynamic_cast<const ModelOptQuantConfig*>(quant.get());
  if (!modelopt || !modelopt->is_layer_excluded(kda + "q_proj"))
    throw std::runtime_error("fixture requires checkpoint's excluded KDA projections");
  LinearOptions opts{.bias = false, .tp_group = {rank, 4}};
  MergedColumnParallelRepeatedLinear repeated(hidden, {projection, projection, projection, heads}, {hd, hd}, opts);
  ColumnParallelBatchedLinear batched(2, hd, projection, at::kBFloat16, {rank, 4});
  weights.add(repeated, kda + "fused_qkvbfg_a_proj");
  weights.add(batched, kda + "fused_fg_b_proj");
  for (const auto* p : {"q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj", "f_b_proj", "g_b_proj"}) add_sources(kda + p);
  auto conv_opts = opts; conv_opts.params_dtype = at::kFloat;
  MergedColumnParallelLinear conv(conv_size, {projection, projection, projection}, conv_opts);
  conv.param("weight").data = conv.param("weight").data.unsqueeze(1);
  weights.add(conv, kda + "qkv_conv1d");
  for (const auto* p : {"q_conv1d", "k_conv1d", "v_conv1d"}) add_sources(kda + p);
  auto a = at::empty({1, 1, heads / 4, 1}, at::kFloat), dt = at::empty({projection / 4}, at::kFloat);
  weights.add(kda + "A_log", a, [rank, heads](Parameter& p, const at::Tensor& t, const LoadedShardId&) { p.data.copy_(t.narrow(2, rank * heads / 4, heads / 4)); });
  weights.add(kda + "dt_bias", dt, [rank, projection](Parameter& p, const at::Tensor& t, const LoadedShardId&) { p.data.copy_(t.narrow(0, rank * projection / 4, projection / 4)); });
  names.insert(original(kda + "A_log")); names.insert(original(kda + "dt_bias"));
  ReplicatedLinear mla(hidden, config.integer("q_lora_rank") + config.integer("kv_lora_rank") + config.integer("qk_rope_head_dim"), LinearOptions{.bias = false});
  weights.add(mla, dsa + "fused_qkv_a_proj_with_mqa");
  add_sources(dsa + "q_a_proj"); add_sources(dsa + "kv_a_proj_with_mqa");
  const auto dense_layer = std::int64_t{0};
  const auto moe_layer = config.integer("first_k_dense_replace");
  std::vector<std::unique_ptr<LinearBase>> mlps;
  for (bool shared : {false, true}) {
    const auto prefix = "model.layers." + std::to_string(shared ? moe_layer : dense_layer) + ".mlp." + (shared ? "shared_experts." : "");
    const auto intermediate = shared ? config.integer("moe_intermediate_size") * config.integer("n_shared_experts") : config.integer("intermediate_size");
    auto qopts = opts; qopts.quant_config = quant.get(); qopts.prefix = prefix + "gate_up_proj";
    mlps.push_back(std::make_unique<MergedColumnParallelLinear>(hidden, std::vector<std::int64_t>{intermediate, intermediate}, qopts));
    weights.add(*mlps.back(), qopts.prefix);
    qopts.prefix = prefix + "down_proj";
    mlps.push_back(std::make_unique<RowParallelLinear>(intermediate, hidden, qopts, true, false));
    weights.add(*mlps.back(), qopts.prefix);
    for (const auto* p : {"gate_proj", "up_proj", "down_proj"}) add_sources(prefix + p);
  }
  // Raw replicated mHC and visual parameters exercise the same lazy iterator
  // without substituting a vision forward or omitting its checkpoint namespace.
  for (const auto& name : {kda.substr(0, kda.find("self_attn.")) + "hc_attn_fn",
                          std::string("model.visual.blocks.0.attn.qkv.weight")}) {
    const auto src = name.starts_with("model.visual") ? name : original(name);
    const auto info = checkpoint.tensor_info(src);
    auto value = at::empty(info.shape, at::TensorOptions().dtype(dtype(info.dtype)));
    weights.add(glm5_next_parameter_name(src), value);
    names.insert(src);
  }
  const auto mlp = "model.layers." + std::to_string(moe_layer) + ".mlp";
  const auto prefix = mlp + ".";
  weights.expert_params_mapping = FusedMoE::make_expert_params_mapping("gate_proj", "down_proj", "up_proj", config.integer("n_routed_experts"));
  // Routed experts go through the model's own registration (one expert).
  std::vector<at::Tensor> storage; storage.reserve(8);
  std::vector<std::pair<std::string, at::Tensor*>> experts;
  for (bool down : {false, true}) for (const auto* suffix : {"weight", "weight_scale", "weight_scale_2", "input_scale"}) {
    const auto src = original(prefix + "experts.0." + (down ? "down_proj." : "gate_proj.") + suffix);
    const auto info = checkpoint.tensor_info(src);
    auto shape = info.shape;
    if (shape.empty()) shape.push_back(1);
    if (shape.size() > 1) shape[down ? 1 : 0] /= 4;
    if (!down) shape[0] *= 2;
    shape.insert(shape.begin(), 1);
    storage.push_back(at::empty(shape, at::TensorOptions().dtype(dtype(info.dtype))));
    experts.emplace_back(std::string(down ? "w2_" : "w13_") + suffix, &storage.back());
    names.insert(src);
    if (!down) names.insert(original(prefix + "experts.0.up_proj." + suffix));
  }
  glm5_next_register_routed_experts(weights, mlp, experts, rank, 4, up_first);
  weights.after_loading.clear();  // checkpoint storage; GPU preprocessing is separately replayed
  glm5_next_load_weights(weights, [&](auto&& visit) {
    for (auto i = names.rbegin(); i != names.rend(); ++i) visit(*i, [&] { return checkpoint.view(*i); });
  }, config.integer("num_hidden_layers"));
  for (const auto& [name, p] : weights.parameters) std::cout << rank << ' ' << name << ' ' << hash(p->data) << '\n';
}
}
int main(int argc, char** argv) {
  try {
    // LAYOUT: the NVFP4 MoE quant method whose expert load order is replayed.
    const std::string layout = argc == 3 ? argv[2] : "marlin";
    if (argc < 2 || argc > 3 || (layout != "marlin" && layout != "trtllm"))
      throw std::invalid_argument("usage: checkpoint_replay MODEL [marlin|trtllm]");
    const bool up_first = layout == "trtllm" ? ModelOptNvFp4TrtllmMoEMethod().load_up_proj_weight_first()
                                             : ModelOptNvFp4FusedMoEMethod().load_up_proj_weight_first();
    for (int rank = 0; rank < 4; ++rank) replay(argv[1], rank, up_first);
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
