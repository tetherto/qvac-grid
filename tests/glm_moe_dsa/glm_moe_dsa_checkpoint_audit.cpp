// GlmMoeDsaForCausalLM checkpoint audit (CPU, no weight reads).
//
// Walks the checkpoint's model.safetensors.index.json, reads each shard's
// safetensors header, and loads meta tensors of the recorded shapes/dtypes
// through the model's own routes and the shared TP loaders (target and
// NEXTN graphs, every valid TP size up to 8). Passes only when every
// indexed tensor is consumed by exactly one graph, every parameter of both
// graphs is complete, and rank-local shapes match. Also checks config
// validation and the routes of representative names.
//
//   glm_moe_dsa_checkpoint_audit [<checkpoint dir>] [--headers <name->[dtype,shape] json>]
// The directory defaults to $QVAC_GRID_TEST_GLM_MOE_DSA_MODEL; missing -> skip (77).
// --headers replaces the shard headers (for a host without the shards).

#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_parameters.h"
#include "qvac_grid/model_loader/safetensors.h"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>

using namespace qvac_grid;

namespace {
struct Header { std::string dtype; std::vector<std::int64_t> shape; };

std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read " + path.string());
  std::ostringstream text; text << input.rdbuf();
  return text.str();
}
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
at::ScalarType dtype_of(const std::string& name) {
  if (name == "BF16") return at::kBFloat16;
  if (name == "F8_E4M3") return at::kFloat8_e4m3fn;
  if (name == "F32") return at::kFloat;
  if (name == "F16") return at::kHalf;
  if (name == "U8") return at::kByte;
  throw std::runtime_error("unexpected safetensors dtype " + name);
}
template <class F> bool throws(F&& f) {
  try { f(); } catch (const std::invalid_argument&) { return true; }
  return false;
}

void check_config_rejections(const json::Value& base) {
  const auto mutated = [&](auto&& edit) {
    auto object = base.object();
    edit(object);
    return json::Value(std::move(object));
  };
  require(!throws([&] { (void)GlmMoeDsaConfig::from_value(base); }), "checkpoint config rejected");
  const auto rejects = [&](const char* what, auto&& edit) {
    require(throws([&] { (void)GlmMoeDsaConfig::from_value(mutated(edit)); }),
            std::string("config accepted with ") + what);
  };
  rejects("softmax scoring", [](auto& c) { c["scoring_func"] = json::Value(std::string("softmax")); });
  rejects("learnable sinks", [](auto& c) { c["learnable_sink"] = json::Value(true); });
  rejects("pooled index", [](auto& c) { c["index_kpool"] = json::Value(std::int64_t{4}); });
  rejects("tied embeddings", [](auto& c) { c["tie_word_embeddings"] = json::Value(true); });
  rejects("yarn rope", [](auto& c) {
    auto rope = c.at("rope_parameters").object();
    rope["rope_type"] = json::Value(std::string("yarn"));
    c["rope_parameters"] = json::Value(std::move(rope));
  });
  rejects("dense/sparse disagreement", [](auto& c) {
    c["first_k_dense_replace"] = json::Value(c.at("first_k_dense_replace").integer() + 1);
  });
  rejects("shared first indexer", [](auto& c) {
    auto types = c.at("indexer_types").array();
    types[0] = json::Value(std::string("shared"));
    c["indexer_types"] = json::Value(std::move(types));
  });
  const auto quant = [&](auto&& edit) {
    return [edit](auto& c) {
      auto q = c.at("quantization_config").object();
      edit(q);
      c["quantization_config"] = json::Value(std::move(q));
    };
  };
  if (base.object().at("quantization_config").object().at("quant_method").string() == "modelopt") {
    // ModelOpt MIXED_PRECISION: group-16 NVFP4 routed experts, FP8 dense layers.
    const auto entry = [](const char* algo, std::int64_t group) {
      json::Value::Object e;
      e["quant_algo"] = json::Value(std::string(algo));
      if (group) e["group_size"] = json::Value(group);
      return json::Value(std::move(e));
    };
    const auto layer = [&](const std::string& name, json::Value value) {
      return quant([=](auto& q) {
        auto layers = q.at("quantized_layers").object();
        layers[name] = value;
        q["quantized_layers"] = json::Value(std::move(layers));
      });
    };
    rejects("plain NVFP4", quant([](auto& q) { q["quant_algo"] = json::Value(std::string("NVFP4")); }));
    rejects("NVFP4 attention", layer("model.layers.5.self_attn.q_b_proj", entry("NVFP4", 16)));
    rejects("group-32 NVFP4 experts", layer("model.layers.5.mlp.experts", entry("NVFP4", 32)));
    rejects("FP8 routed experts", layer("model.layers.5.mlp.experts", entry("FP8", 0)));
    rejects("no quantized layers", quant([](auto& q) { q.erase("quantized_layers"); }));
  } else {
    rejects("per-tensor fp8", quant([](auto& q) { q.erase("weight_block_size"); }));
  }
  const auto config = GlmMoeDsaConfig::from_value(base);
  require(throws([&] { config.validate_tensor_parallel_size(3); }), "TP3 accepted");
  require(throws([&] { config.validate_tensor_parallel_size(128); }), "TP128 accepted");
  // indexer_types must agree with the index_topk_freq/offset rule
  // the checkpoint also states; indexer_types takes precedence.
  auto without_types = mutated([](auto& c) { c.erase("indexer_types"); });
  const auto by_rule = GlmMoeDsaConfig::from_value(without_types);
  for (std::int64_t l = 0; l < config.num_hidden_layers; ++l)
    require(by_rule.skips_topk(l) == config.skips_topk(l),
            "indexer_types and index_topk_freq/offset disagree at layer " + std::to_string(l));
}

void check_routes(const GlmMoeDsaConfig& c) {
  using Kind = GlmMoeDsaWeightRoute::Kind;
  const GlmMoeDsaMappingOptions target{c.num_hidden_layers, c.n_routed_experts, 1, false};
  const GlmMoeDsaMappingOptions draft{c.num_hidden_layers, c.n_routed_experts, 0, true};
  const auto sparse = std::to_string(c.first_k_dense_replace);
  const auto L = std::to_string(c.num_hidden_layers);
  auto r = glm_moe_dsa_weight_route("model.layers." + sparse + ".mlp.shared_experts.up_proj.weight_scale_inv", target);
  require(r.kind == Kind::Expert && r.expert == c.n_routed_experts && r.expert_shard == "w3" &&
          r.parameter == "model.layers." + sparse + ".mlp.experts.w13_weight_scale_inv", "fused shared route");
  r = glm_moe_dsa_weight_route("model.layers.0.self_attn.kv_a_proj_with_mqa.weight", target);
  require(r.kind == Kind::FusedQkvA && r.part == "kv" &&
          r.parameter == "model.layers.0.self_attn.fused_qkv_a_proj_with_mqa.weight", "qkv_a route");
  r = glm_moe_dsa_weight_route("model.layers.0.mlp.up_proj.weight", target);
  require(r.kind == Kind::Stacked && r.shard == 1 && r.parameter == "model.layers.0.mlp.gate_up_proj.weight",
          "dense stacked route");
  r = glm_moe_dsa_weight_route("model.layers.0.self_attn.indexer.wk.weight_scale_inv", target);
  require(r.kind == Kind::FusedIndexerWk && r.part == "wk_scale", "indexer wk route");
  r = glm_moe_dsa_weight_route("model.layers." + L + ".eh_proj.weight", target);
  require(r.kind == Kind::Skip, "target must leave the NEXTN layer to the draft");
  r = glm_moe_dsa_weight_route("model.layers." + L + ".eh_proj.weight", draft);
  require(r.kind == Kind::Direct && r.parameter == "model.eh_proj.weight", "NEXTN eh_proj route");
  r = glm_moe_dsa_weight_route("model.layers." + L + ".mlp.shared_experts.down_proj.weight", draft);
  require(r.kind == Kind::Direct && r.parameter == "model.decoder.mlp.shared_experts.down_proj.weight",
          "NEXTN keeps its shared expert unfused");
  r = glm_moe_dsa_weight_route("model.embed_tokens.weight", draft);
  require(r.kind == Kind::Skip, "NEXTN must share the target embedding");
}
}  // namespace

int main(int argc, char** argv) {
  std::filesystem::path directory;
  std::filesystem::path headers_override;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--headers" && i + 1 < argc) headers_override = argv[++i];
    else directory = arg;
  }
  if (directory.empty())
    if (const char* env = std::getenv("QVAC_GRID_TEST_GLM_MOE_DSA_MODEL")) directory = env;
  if (directory.empty() || !std::filesystem::is_regular_file(directory / "config.json") ||
      !std::filesystem::is_regular_file(directory / "model.safetensors.index.json")) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: GlmMoeDsa checkpoint (config + index) missing\n";
    return 77;
  }
  try {
    const auto raw = json::parse(read_file(directory / "config.json"));
    check_config_rejections(raw);
    const auto config = GlmMoeDsaConfig::from_value(raw);
    check_routes(config);

    // The index names every tensor and its shard.
    const auto index = json::parse(read_file(directory / "model.safetensors.index.json"));
    std::map<std::string, std::string> weight_map;
    std::set<std::string> shards;
    for (const auto& [name, file] : index.object().at("weight_map").object()) {
      weight_map.emplace(name, file.string());
      shards.insert(file.string());
    }
    std::map<std::string, Header> headers;
    if (!headers_override.empty()) {
      for (const auto& [name, value] : json::parse(read_file(headers_override)).object()) {
        Header h{value.array()[0].string(), {}};
        for (const auto& d : value.array()[1].array()) h.shape.push_back(d.integer());
        headers.emplace(name, std::move(h));
      }
    } else {
      for (const auto& shard : shards) {
        const auto path = directory / shard;
        if (!std::filesystem::is_regular_file(path)) {
          std::cout << "QVAC_GRID_TEST_SKIPPED: shard " << shard << " missing (use --headers)\n";
          return 77;
        }
        SafetensorsFile file(path);
        for (const auto& [name, info] : file.tensors()) {
          require(weight_map.contains(name) && weight_map.at(name) == shard,
                  "shard tensor not in the index under its file: " + name);
          headers.emplace(name, Header{info.dtype, info.shape});
        }
      }
    }
    for (const auto& [name, file] : weight_map)
      require(headers.contains(name), "indexed tensor has no header: " + name);
    require(headers.size() == weight_map.size(), "headers list tensors the index does not");

    const auto visit_all = [&](const GlmMoeDsaParameters::Visit& visit) {
      for (const auto& [name, header] : headers)
        visit(name, [&header] {
          return at::empty(header.shape, at::TensorOptions().device(at::kMeta).dtype(dtype_of(header.dtype)));
        });
    };
    std::size_t checked = 0;
    for (const std::int64_t tp : {1, 2, 4, 8}) {
      try { config.validate_tensor_parallel_size(tp); }
      catch (const std::invalid_argument& e) {
        std::cout << "TP" << tp << " rejected by config: " << e.what() << '\n';
        continue;
      }
      for (const std::int64_t rank : std::set<std::int64_t>{0, tp - 1}) {
        // The serving layout: TRT-LLM's [up; gate] expert rows on even TP sizes.
        // ModelOpt NVFP4 experts keep the BF16 shared expert unfused.
        const auto fused = config.nvfp4_experts ? 0 : config.n_shared_experts;
        GlmMoeDsaParameters target(config, {.tp = {rank, tp}, .num_fused_shared_experts = fused,
                                            .moe_runner_backend = tp % 2 ? "" : "flashinfer_trtllm"});
        const auto t = target.load(visit_all);
        std::size_t draft_routed = 0;
        if (config.num_nextn_predict_layers) {
          GlmMoeDsaParameters draft(config, {.tp = {rank, tp}, .nextn = true});
          const auto d = draft.load(visit_all);
          draft_routed = d.routed;
          // Rank-local NEXTN shapes and absorption tensors.
          const auto heads = config.num_attention_heads / tp;
          const auto& w_kc = draft.w_kc(config.nextn_layer_id());
          require(w_kc.sizes() == at::IntArrayRef({heads, config.qk_nope_head_dim, config.kv_lora_rank}) &&
                  w_kc.scalar_type() == at::kBFloat16, "NEXTN W_KC shape");
          require(draft.tensor("model.decoder.mlp.experts.w2_weight").size(0) == config.n_routed_experts,
                  "NEXTN routed experts must not include a fused shared slot");
        }
        // Each indexed tensor is consumed by exactly one graph.
        require(t.routed + draft_routed == headers.size(),
                "TP" + std::to_string(tp) + ": " + std::to_string(t.routed) + " target + " +
                std::to_string(draft_routed) + " NEXTN tensors consumed of " +
                std::to_string(headers.size()));
        // Rank-local target shapes.
        const auto heads = config.num_attention_heads / tp;
        const auto sparse = std::to_string(config.first_k_dense_replace);
        const auto& w13 = target.tensor("model.layers." + sparse + ".mlp.experts.w13_weight");
        require(w13.size(0) == config.n_routed_experts + fused &&
                w13.size(1) == 2 * config.moe_intermediate_size / tp &&
                w13.size(2) == (config.nvfp4_experts ? config.hidden_size / 2 : config.hidden_size),
                "routed+shared expert storage shape");
        const auto& w_vc = target.w_vc(0);
        require(w_vc.sizes() == at::IntArrayRef({heads, config.kv_lora_rank, config.v_head_dim}), "W_VC shape");
        require(target.tensor("model.layers.0.self_attn.indexer.wk_weights_proj.weight").sizes() ==
                    at::IntArrayRef({config.index_head_dim + config.index_n_heads, config.hidden_size}),
                "fused indexer wk_weights_proj shape");
        for (const auto layer : target.layer_ids())
          require(target.owns_indexer(layer) ==
                      target.has("model.layers." + std::to_string(layer) +
                                 ".self_attn.indexer.wq_b.weight"),
                  "indexer ownership");
        checked += t.routed + draft_routed;
        std::cout << "TP" << tp << " rank " << rank << ": target " << t.routed << ", NEXTN "
                  << draft_routed << " of " << headers.size() << " tensors; skipped:";
        for (const auto& [reason, count] : t.skipped) std::cout << " [target] " << reason << '=' << count;
        std::cout << '\n';
      }
    }
    // Expert parallelism: each rank keeps its contiguous expert block at the
    // full intermediate width (TP / EP = 1) and skips the other ranks' experts.
    for (const std::int64_t ep : {8}) {
      try { config.validate_tensor_parallel_size(ep); } catch (const std::invalid_argument&) { continue; }
      if (config.n_routed_experts % ep) continue;
      const auto local = config.n_routed_experts / ep;
      for (const std::int64_t rank : std::set<std::int64_t>{0, ep - 1}) {
        GlmMoeDsaParameters target(config, {.tp = {rank, ep}, .ep_size = ep,
                                            .moe_runner_backend = "flashinfer_trtllm"});
        const auto t = target.load(visit_all);
        GlmMoeDsaParameters::LoadReport d;
        if (config.num_nextn_predict_layers) {
          // DeepseekModelNextN's MoE takes the same expert-parallel groups.
          GlmMoeDsaParameters draft(config, {.tp = {rank, ep}, .nextn = true, .ep_size = ep,
                                             .moe_runner_backend = "flashinfer_trtllm"});
          d = draft.load(visit_all);
        }
        const auto other = [](const GlmMoeDsaParameters::LoadReport& r) {
          const auto found = r.skipped.find("expert of another expert-parallel rank");
          return found == r.skipped.end() ? std::size_t{0} : found->second;
        };
        require(t.routed + d.routed + other(t) + other(d) == headers.size(),
                "EP" + std::to_string(ep) + ": every tensor is consumed or owned by another expert rank");
        const auto sparse = std::to_string(config.first_k_dense_replace);
        const auto& w13 = target.tensor("model.layers." + sparse + ".mlp.experts.w13_weight");
        require(w13.size(0) == local && w13.size(1) == 2 * config.moe_intermediate_size,
                "EP expert storage: local experts at the full intermediate width");
        std::cout << "TP" << ep << "/EP" << ep << " rank " << rank << ": target " << t.routed
                  << ", NEXTN " << d.routed << ", other ranks' experts " << other(t) << '\n';
      }
    }
    require(checked > 0, "no TP size was audited");
    std::cout << "GlmMoeDsa checkpoint audit passed: " << headers.size()
              << " tensors, indexer layers " << config.indexer_layer_ids().size() << '\n';
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
