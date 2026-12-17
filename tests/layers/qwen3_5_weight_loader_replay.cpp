#include "qvac_grid/model_loader/packed_weight_loader.h"
#include "qvac_grid/models/qwen3_5/qwen3_5_weight_loader.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/gdn_weight_loader.h"
#include "qvac_grid/model_loader/kv_cache_weight_loader.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include <fstream>
#include <iostream>
#include <sstream>

using namespace qvac_grid;

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    TorchCheckpoint checkpoint(argv[1]);
    std::ifstream file(std::filesystem::path(argv[1]) / "cases.json");
    std::stringstream contents; contents << file.rdbuf();
    const auto cases = json::parse(contents.str());
    std::size_t count = 0, case_id = 0;
    for (const auto& spec : cases.array()) {
      const bool mtp = spec.at("mtp").boolean();
      const bool quantized = spec.at("quantized").boolean();
      ModelOptFp4Config quant(true, std::string("FP8"), 16, {}, {});
      LinearOptions options{.bias = false, .params_dtype = at::kBFloat16,
                            .quant_config = quantized ? &quant : nullptr,
                            .tp_group = {spec.at("rank").integer(), spec.at("tp").integer()}};
      std::map<std::string, std::unique_ptr<LinearBase>> modules;
      modules["model.layers.0.qkv_proj"] = std::make_unique<QKVParallelLinear>(128, 16, 8, 2, options);
      modules["model.layers.0.o_proj"] = std::make_unique<RowParallelLinear>(128, 128, options, true, false);
      modules["model.layers.0.mlp.gate_up_proj"] = std::make_unique<MergedColumnParallelLinear>(128, std::vector<std::int64_t>{256, 256}, options);
      modules["model.layers.0.mlp.down_proj"] = std::make_unique<RowParallelLinear>(256, 128, options, true, false);
      if (!mtp) {
        for (const auto& [name, widths] : std::map<std::string, std::vector<std::int64_t>>{
            {"in_proj_qkvz", {64, 64, 128, 128}}, {"in_proj_ba", {8, 8}}}) {
          auto module = std::make_unique<MergedColumnParallelLinear>(128, widths, options);
          bind_packed_weight_loaders(*module);
          modules["model.layers.1.linear_attn." + name] = std::move(module);
        }
      }
      Fp8Config fp8(true, "dynamic", {}, std::array<std::int64_t, 2>{32, 32}, {});
      if (!mtp) {
        auto fp8_options = options;
        fp8_options.quant_config = &fp8;
        auto block = std::make_unique<MergedColumnParallelLinear>(128, std::vector<std::int64_t>(4, 128), fp8_options);
        bind_packed_weight_loaders(*block);
        modules["model.layers.2.linear_attn.in_proj_qkvz"] = std::move(block);
        VocabParallelOptions vocab{.params_dtype = at::kBFloat16, .tp_group = options.tp_group};
        modules["model.embed_tokens"] = std::make_unique<VocabParallelEmbedding>(137, 128, vocab);
        modules["lm_head"] = std::make_unique<ParallelLMHead>(137, 128, vocab);
      }
      ModelWeights params;
      params.name_mapper = [mtp](std::string name) { return qwen3_5_parameter_name(std::move(name), mtp); };
      const auto production_name = [mtp](std::string name) {
        if (name.starts_with("model.")) name.replace(0, 6, mtp ? "mtp." : "model.language_model.");
        const auto pos = name.find("layers.0.");
        if (pos != std::string::npos && name.find(".mlp.") == std::string::npos)
          name.insert(pos + 9, "self_attn.");
        return name;
      };
      at::Tensor conv, a_log, dt_bias, norm;
      if (!mtp) {
        const auto tp = options.tp_group.world_size, rank = options.tp_group.rank_in_group;
        conv = at::empty({256 / tp, 4}, at::kBFloat16);
        a_log = at::empty({8 / tp}, at::kFloat);
        dt_bias = at::ones({8 / tp}, at::kBFloat16);
        norm = at::empty({16}, at::kBFloat16);
        const auto prefix = production_name("model.layers.1.linear_attn.");
        params.add(prefix + "conv1d.weight", conv, gdn_conv_weight_loader({64,64,128}, rank, tp));
        params.add(prefix + "A_log", a_log, gdn_head_weight_loader(rank, tp));
        params.add(prefix + "dt_bias", dt_bias, gdn_head_weight_loader(rank, tp), false);
        params.add(prefix + "norm.weight", norm);
      }
      auto key = at::ones({}, at::kFloat), value = at::ones({}, at::kFloat);
      register_kv_cache_scales(params, production_name("model.layers.0"), options.quant_config, key, value);
      if (mtp && (params.parameters.contains("model.layers.0.attn.k_scale") ||
                  params.parameters.contains("model.layers.0.attn.v_scale")))
        throw std::runtime_error("unquantized MTP registered KV scales");
      for (const auto& [name, module] : modules) params.add(*module, production_name(name));
      // Test loading on CPU, before GPU-only layout postprocessing on both sides.
      params.after_loading.clear();
      std::size_t call_index = 0;
      for (auto& [name, parameter] : params.parameters) {
        if (!name.ends_with(".input_scale") && name.find(".attn.") == std::string::npos)
          parameter->data.fill_(1);
        parameter->weight_loader = [&, name, original = parameter->weight_loader](
            Parameter& param, const at::Tensor& source, const LoadedShardId& shard) {
          const auto& expected = spec.at("calls").array().at(call_index++).array();
          if (expected[0].string() != name) throw std::runtime_error("parameter routing mismatch: " + name);
          const auto& id = expected[1];
          bool same = false;
          if (std::holds_alternative<std::monostate>(shard)) same = id.is_null();
          if (const auto* i = std::get_if<std::int64_t>(&shard)) same = id.integer() == *i;
          if (const auto* s = std::get_if<std::string>(&shard)) same = id.string() == *s;
          if (const auto* ids = std::get_if<std::vector<std::int64_t>>(&shard)) {
            same = id.array().size() == ids->size();
            for (std::size_t i = 0; same && i < ids->size(); ++i) same = id.array()[i].integer() == (*ids)[i];
          }
          if (!same) throw std::runtime_error("shard routing mismatch: " + name);
          original(param, source, shard);
        };
      }
      const auto loaded = qwen3_5_load_weights(params, [&](auto&& visit) {
        for (const auto& input : spec.at("inputs").array())
          visit(input.array()[0].string(), [&] { return checkpoint.view(input.array()[1].string()); });
      }, mtp);
      bool kv_error = false;
      if (has_modelopt_kv_cache_method(options.quant_config)) {
        try { process_kv_cache_scales(key, value); }
        catch (const c10::Error&) { kv_error = true; }
      }
      if (kv_error != spec.at("kv_error").boolean()) throw std::runtime_error("KV scale error mismatch");
      if (call_index != spec.at("calls").array().size()) throw std::runtime_error("loader call count mismatch");
      std::set<std::string> expected_loaded;
      for (const auto& name : spec.at("loaded").array()) expected_loaded.insert(name.string());
      if (loaded != expected_loaded) throw std::runtime_error("loaded parameter names mismatch");
      for (const auto& [name, param] : params.parameters) {
        auto expected = checkpoint.view("out." + std::to_string(case_id) + "." + name);
        if (name.ends_with("conv1d.weight")) expected = expected.squeeze(1);
        if (param->data.sizes() != expected.sizes() || param->data.scalar_type() != expected.scalar_type() ||
            !at::equal(param->data.contiguous().reshape({-1}).view(at::kByte), expected.contiguous().reshape({-1}).view(at::kByte)))
          throw std::runtime_error("parameter bytes mismatch: " + name);
        ++count;
      }
      ++case_id;
    }
    // A partial stack must fail before postprocessing can consume empty rows.
    {
      MergedColumnParallelLinear layer(4, {4, 4}, LinearOptions{.bias = false});
      ModelWeights params;
      params.add(layer, "model.layers.0.mlp.gate_up_proj");
      bool processed = false;
      params.after_loading.push_back([&] { processed = true; });
      bool rejected = false;
      try {
        qwen3_5_load_weights(params, [&](auto&& visit) {
          visit("model.layers.0.mlp.gate_proj.weight", [] { return at::ones({4, 4}); });
        });
      } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("incomplete stack") != std::string::npos;
      }
      if (!rejected || processed) throw std::runtime_error("partial stack was not rejected before processing");
    }
    // Defaults are optional; uninitialized weights and scales remain strict.
    for (const auto* missing : {"weight", "weight_scale_2"}) {
      ModelOptFp4Config quant(true, std::nullopt, 16, {}, {});
      RowParallelLinear layer(128, 128, LinearOptions{.bias = false, .quant_config = &quant}, true, false);
      ModelWeights params;
      params.add(layer, "model.layers.0.o_proj");
      params.after_loading.clear();
      bool processed = false, rejected = false;
      params.after_loading.push_back([&] { processed = true; });
      try {
        qwen3_5_load_weights(params, [&](auto&& visit) {
          for (const auto& name : layer.parameter_names()) {
            if (name == missing || name == "input_scale") continue;
            visit("model.layers.0.self_attn.o_proj." + name,
                  [&] { return at::ones_like(layer.param(name).data); });
          }
        });
      } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("no parameter") != std::string::npos;
      }
      if (!rejected || processed) throw std::runtime_error("missing required NVFP4 parameter accepted");
    }
    std::cout << "PASS cases=" << case_id << " parameters=" << count << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
