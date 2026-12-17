#include "qvac_grid/layers/quantization/quantization_config.h"

#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "json_config.h"

#include <optional>
#include <stdexcept>

namespace qvac_grid {

const std::vector<QuantizationMethodEntry>& quantization_methods() {
  // BASE_QUANTIZATION_METHODS on CUDA (with "mxfp4"), in registry order. An
  // empty factory is a registered method that is not implemented.
  static const std::vector<QuantizationMethodEntry> methods{
      {"fp8", Fp8Config::from_config},
      {"mxfp8", Fp8Config::from_config},
      {"minimax_m3_nvfp4", {}},
      {"blockwise_int8", {}},
      {"modelopt", ModelOptFp8Config::from_config},
      {"modelopt_fp8", ModelOptFp8Config::from_config},
      {"modelopt_fp4", ModelOptFp4Config::from_config},
      {"nvfp4_online", {}},
      {"modelopt_mixed", ModelOptMixedPrecisionConfig::from_config},
      {"w8a8_int8", {}},
      {"w8a8_fp8", {}},
      {"awq", {}},
      {"awq_marlin", {}},
      {"bitsandbytes", {}},
      {"gguf", {}},
      {"gptq_marlin", {}},
      {"moe_wna16", {}},
      {"compressed-tensors", {}},
      {"w4afp8", {}},
      {"petit_nvfp4", {}},
      {"quark", {}},
      {"quark_mxfp4", {}},
      {"auto-round", {}},
      {"auto-round-int8", {}},
      {"modelslim", {}},
      {"quark_int4fp8_moe", {}},
      {"humming", {}},
      {"mxfp_w4a8", {}},
      {"mxfp4", {}},
  };
  return methods;
}

std::unique_ptr<QuantizationConfig> get_quantization_config(std::string_view quantization,
                                                            const json::Value& config) {
  std::string available;
  for (const auto& method : quantization_methods()) {
    if (method.name == quantization) {
      if (!method.factory)
        throw std::invalid_argument("quantization method " + std::string(quantization) +
                                    " is not ported");
      return method.factory(config);
    }
    available += (available.empty() ? "" : ", ") + std::string(method.name);
  }
  throw std::invalid_argument("Invalid quantization method: " + std::string(quantization) +
                              ". Available methods: [" + available + "]");
}

// --- is_layer_skipped -------------------------------------------------------

namespace {
using namespace quantization_detail;
}  // namespace

bool is_layer_skipped(std::string_view prefix, const std::vector<std::string>& ignored_layers,
                      const PackedModulesMapping& fused_mapping) {
  static const PackedModulesMapping kFallbackFusedShards{
      {"qkv_proj", {"q_proj", "k_proj", "v_proj"}},
      {"gate_up_proj", {"gate_proj", "up_proj"}},
  };
  const auto proj_name = split(prefix, '.').back();
  const auto& fused = fused_mapping.contains(proj_name) ? fused_mapping : kFallbackFusedShards;
  const auto matches = [&](std::string_view candidate) {
    return std::any_of(ignored_layers.begin(), ignored_layers.end(),
                       [&](const std::string& ignored) {
                         return module_path_match(ignored, candidate);
                       });
  };
  if (const auto shards = fused.find(proj_name); shards != fused.end()) {
    std::optional<bool> skipped;
    for (const auto& shard : shards->second) {
      const bool shard_skipped =
          matches(python_replace_all(std::string(prefix), proj_name, shard));
      if (!skipped) skipped = shard_skipped;
      else if (*skipped != shard_skipped)
        throw std::invalid_argument("Detected some but not all shards of " +
                                    std::string(prefix) +
                                    " are quantized. All shards of fused layers to have the "
                                    "same precision.");
    }
    return skipped.value_or(false);
  }
  bool skipped = matches(prefix);
  const std::string text(prefix);
  if (text.find("gate_up_proj") != std::string::npos) {
    const auto gate = python_replace_all(text, "gate_up_proj", "gate_proj");
    const auto up = python_replace_all(text, "gate_up_proj", "up_proj");
    const auto listed = [&](const std::string& name) {
      return std::find(ignored_layers.begin(), ignored_layers.end(), name) !=
             ignored_layers.end();
    };
    if (listed(gate) && listed(up)) skipped = true;
  } else if (text.find("experts") != std::string::npos) {
    skipped = skipped || std::any_of(ignored_layers.begin(), ignored_layers.end(),
                                     [&](const std::string& layer) {
                                       return layer.find("experts") != std::string::npos &&
                                              layer.find(text) != std::string::npos;
                                     });
  }
  return skipped;
}

// --- get_quant_config -------------------------------------------------------

namespace {


// The ModelOpt section, unwrapping up to two `quantization` levels.
const json::Value* unwrap_modelopt(const json::Value& config) {
  const json::Value* quantization = get_non_null(config, "quantization");
  if (!quantization) quantization = &config;
  if (!quantization->is_object()) return nullptr;
  const auto* nested = get_non_null(*quantization, "quantization");
  return nested && nested->is_object() ? nested : quantization;
}

// The quant_method of a ModelOpt section (MXFP8 is not supported and refuses
// to start).
std::optional<std::string> parse_modelopt_quant_method(const json::Value& config) {
  const auto* section = unwrap_modelopt(config);
  if (!section || section->object().empty()) return std::nullopt;
  const auto quant_algo = get_string(*section, "quant_algo");
  if (quant_algo == "MIXED_PRECISION") {
    bool nvfp4 = false;
    if (const auto* layers = get_non_null(*section, "quantized_layers"); layers && layers->is_object())
      for (const auto& [_, info] : layers->object()) {
        if (!info.is_object()) continue;
        const auto algo = upper(get_string(info, "quant_algo").value_or(""));
        nvfp4 = nvfp4 || algo == "NVFP4" || algo == "W4A16_NVFP4";
      }
    return nvfp4 ? "modelopt_mixed" : "w4afp8";
  }
  if (quant_algo && (quant_algo->find("FP4") != std::string::npos)) return "modelopt_fp4";
  if (quant_algo == "FP8") return "modelopt_fp8";
  if (quant_algo == "MXFP8") return "mxfp8";
  return std::nullopt;
}

json::Value with_packed_mapping(json::Value config, const PackedModulesMapping& mapping) {
  json::Value::Object packed;
  for (const auto& [name, shards] : mapping) {
    json::Value::Array list;
    for (const auto& shard : shards) list.emplace_back(shard);
    packed.emplace(name, json::Value(std::move(list)));
  }
  auto object = config.object();
  object["packed_modules_mapping"] = json::Value(std::move(packed));
  return json::Value(std::move(object));
}

}  // namespace

std::unique_ptr<QuantizationConfig> get_quant_config(
    const std::filesystem::path& model_directory,
    const PackedModulesMapping& packed_modules_mapping,
    const WeightsMapper* hf_to_native_mapper) {
  const auto hf_config = load_json(model_directory / "config.json");
  // config.json's quantization_config (a ModelOpt one gains its
  // quant_method), else hf_quant_config.json.
  std::optional<json::Value> checkpoint_quant;
  std::optional<std::string> quant_method;
  if (hf_config)
    if (const auto* section = get_non_null(*hf_config, "quantization_config");
        section && section->is_object()) {
      checkpoint_quant = *section;
      quant_method = get_string(*section, "quant_method");
      if (!quant_method || *quant_method == "modelopt") {
        json::Value::Object wrapper;
        wrapper.emplace("quantization", *section);
        if (const auto parsed = parse_modelopt_quant_method(json::Value(std::move(wrapper))))
          quant_method = parsed;
      }
    }
  std::optional<json::Value> file_config;
  if (!checkpoint_quant) {
    file_config = load_json(model_directory / "hf_quant_config.json");
    if (!file_config) return nullptr;
    quant_method = parse_modelopt_quant_method(*file_config);
    if (!quant_method)
      throw std::invalid_argument("hf_quant_config.json is not a ModelOpt config this port reads");
  }
  if (!quant_method)
    throw std::invalid_argument("the checkpoint's quantization_config has no quant_method");
  // Without --quantization, the overrides keep the checkpoint's ModelOpt
  // method.
  const auto method = lower(*quant_method);
  // get_quant_config: config.json's section, else the config file.
  const auto& source = checkpoint_quant ? *checkpoint_quant : *file_config;
  auto result = get_quantization_config(method, with_packed_mapping(source, packed_modules_mapping));
  if (auto* fp8 = dynamic_cast<Fp8Config*>(result.get()); fp8 && hf_config) {
    const auto* text = get_non_null(*hf_config, "text_config");
    fp8->is_fp4_experts = get_string(text ? *text : *hf_config, "expert_dtype") == "fp4";
  }
  if (hf_to_native_mapper) result->apply_weight_name_mapper(*hf_to_native_mapper);
  return result;
}

}  // namespace qvac_grid
