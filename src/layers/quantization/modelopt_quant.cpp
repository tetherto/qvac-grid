#include "qvac_grid/layers/quantization/modelopt_quant.h"

#include "qvac_grid/layers/linear/modelopt_fp4_linear.h"
#include "qvac_grid/layers/linear/modelopt_fp8_linear.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "json_config.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <cctype>
#include <fstream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace qvac_grid {
namespace {

using namespace quantization_detail;

PackedModulesMapping packed_mapping(const json::Value& config) {
  return packed_mapping_of<PackedModulesMapping>(config);
}

// Exclusion pattern as a regex (glob '*' -> regex '.*').
const std::regex& exclusion_pattern(const std::string& pattern) {
  static thread_local std::unordered_map<std::string, std::regex> cache;
  auto found = cache.find(pattern);
  if (found == cache.end())
    found = cache.emplace(pattern, std::regex(python_replace_all(
                                       python_replace_all(pattern, ".", "\\."), "*", ".*")))
                .first;
  return found->second;
}

// `prefix` and its alternative module-path spellings.
std::vector<std::string> prefix_candidates(std::string_view prefix) {
  std::vector<std::string> candidates{std::string(prefix)};
  const auto add = [&](std::string candidate) {
    if (std::find(candidates.begin(), candidates.end(), candidate) == candidates.end())
      candidates.push_back(std::move(candidate));
  };
  if (prefix.ends_with(".lm_head")) add("lm_head");
  constexpr std::string_view kNative = "language_model.model.";
  constexpr std::string_view kHf = "model.language_model.";
  if (prefix.starts_with(kNative)) {
    add(std::string(kHf) + std::string(prefix.substr(kNative.size())));
  } else if (prefix.starts_with(kHf)) {
    add(std::string(kNative) + std::string(prefix.substr(kHf.size())));
    add("model." + std::string(prefix.substr(kHf.size())));
  } else if (prefix.starts_with("model.")) {
    add(std::string(kHf) + std::string(prefix.substr(6)));
  }
  return candidates;
}

// The kv-cache algorithm of a flat (config.json) ModelOpt section.
std::optional<std::string> flat_kv_cache_algo(const json::Value& config, bool fp4_rules) {
  const auto* scheme = get_non_null(config, "kv_cache_scheme");
  if (scheme && scheme->is_object()) {
    const auto type = get_string(*scheme, "type");
    const auto* bits = get_non_null(*scheme, "num_bits");
    const auto num_bits = bits && bits->is_number() ? bits->integer() : -1;
    if (type == "float" && num_bits == 8) return "FP8";
    return fp4_rules ? std::optional<std::string>("auto") : std::nullopt;
  }
  if (fp4_rules && scheme && scheme->is_string()) {
    std::string name = scheme->string();
    name.erase(0, name.find_first_not_of(" \t\n"));
    name.erase(name.find_last_not_of(" \t\n") + 1);
    name = upper(name);
    if (name == "FP8" || name == "FLOAT8") return "FP8";
    if (name == "FP4" || name == "FLOAT4" || name == "NVFP4") return "NVFP4";
    return "auto";
  }
  auto algo = get_string(config, "kv_cache_quant_algo");
  if (fp4_rules && (!algo || algo->empty())) return "auto";
  return algo;
}

const json::Value& quantization_section(const json::Value& config) {
  // The required `quantization` section.
  const auto* section = get_non_null(config, "quantization");
  if (!section)
    throw std::invalid_argument(
        "Cannot find 'quant_algo' in the model's quantization config. Expected either flat "
        "format (config.json) or nested format (hf_quant_config.json).");
  return *section;
}

[[noreturn]] void not_ported(std::string_view method, std::string_view prefix) {
  throw std::invalid_argument(std::string(method) + " is not ported (needed for " +
                              std::string(prefix) + ")");
}

}  // namespace

// --- ModelOptQuantConfig ----------------------------------------------------

ModelOptQuantConfig::ModelOptQuantConfig(std::optional<std::string> kv_cache_quant_algo,
                                         std::vector<std::string> exclude_modules,
                                         PackedModulesMapping packed_modules_mapping)
    : kv_cache_quant_algo_(std::move(kv_cache_quant_algo)),
      exclude_modules_(std::move(exclude_modules)),
      packed_modules_mapping_(std::move(packed_modules_mapping)) {}

void ModelOptQuantConfig::apply_weight_name_mapper(const WeightsMapper& mapper) {
  std::vector<std::string> expanded;
  const auto append = [&](std::string name) {
    if (std::find(expanded.begin(), expanded.end(), name) == expanded.end())
      expanded.push_back(std::move(name));
  };
  for (const auto& name : mapper.apply_list(exclude_modules_)) {
    append(name);
    if (name.starts_with("language_model.")) append(name.substr(15));
  }
  exclude_modules_ = std::move(expanded);
}

bool ModelOptQuantConfig::is_layer_excluded(std::string_view prefix) const {
  if (exclude_modules_.empty()) return false;
  std::vector<std::string> prefixes{std::string(prefix)};
  constexpr std::string_view kLanguageModel = "language_model.";
  if (prefix.starts_with(kLanguageModel))
    prefixes.emplace_back(prefix.substr(kLanguageModel.size()));
  static const std::set<std::string, std::less<>> kFusedPatterns{
      "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj"};
  for (const auto& pattern : exclude_modules_) {
    const auto& compiled = exclusion_pattern(pattern);
    for (const auto& candidate : prefixes) {
      if (std::regex_match(candidate, compiled)) return true;
      for (const auto& part : split(candidate, '.'))
        if (std::regex_match(part, compiled)) return true;
    }
    const auto tail = last_part(pattern);
    if (kFusedPatterns.contains(tail))
      for (const auto& candidate : prefixes)
        if (last_part(candidate).find(tail) != std::string::npos) return true;
  }
  return false;
}

bool ModelOptQuantConfig::is_layer_skipped(std::string_view prefix) const {
  return qvac_grid::is_layer_skipped(prefix, exclude_modules_, packed_modules_mapping_);
}

// --- ModelOptFp8Config ------------------------------------------------------

ModelOptFp8Config::ModelOptFp8Config(bool is_checkpoint_fp8_serialized,
                                     std::optional<std::string> kv_cache_quant_algo,
                                     std::vector<std::string> exclude_modules,
                                     PackedModulesMapping packed_modules_mapping)
    : ModelOptQuantConfig(std::move(kv_cache_quant_algo), std::move(exclude_modules),
                          std::move(packed_modules_mapping)),
      is_checkpoint_fp8_serialized_(is_checkpoint_fp8_serialized) {}

std::unique_ptr<ModelOptFp8Config> ModelOptFp8Config::from_config(const json::Value& config) {
  std::optional<std::string> kv_cache_quant_algo;
  std::vector<std::string> exclude_modules;
  auto quant_method = get_string(config, "quant_algo");
  if (quant_method) {
    kv_cache_quant_algo = flat_kv_cache_algo(config, false);
    exclude_modules = string_list(get_non_null(config, "ignore"));
  } else {
    const auto& section = quantization_section(config);
    quant_method = get_string(section, "quant_algo");
    kv_cache_quant_algo = get_string(section, "kv_cache_quant_algo");
    exclude_modules = string_list(get_non_null(section, "exclude_modules"));
  }
  if (!quant_method)
    throw std::invalid_argument("Cannot find 'quant_algo' in the model's quantization config. ");
  if (*quant_method != "FP8")
    throw std::invalid_argument(
        "ModelOptFp8Config only supports regular FP8 quantization, but found '" +
        *quant_method +
        "'. Use the native 'mxfp8' quantization method for MXFP8 or ModelOptFp4Config for FP4.");
  return std::make_unique<ModelOptFp8Config>(true, kv_cache_quant_algo,
                                             std::move(exclude_modules), packed_mapping(config));
}

std::unique_ptr<LinearMethodBase> ModelOptFp8Config::get_quant_method(
    const LinearBase& layer, std::string_view prefix) const {
  // LinearBase and ParallelLMHead only.
  if (layer.kind() == LayerKind::VocabParallelEmbedding) return nullptr;
  if (is_layer_skipped(prefix) || is_layer_excluded(prefix))
    return std::make_unique<UnquantizedLinearMethod>();
  return std::make_unique<ModelOptFp8LinearMethod>(*this);
}

// --- ModelOptFp4Config ------------------------------------------------------

ModelOptFp4Config::ModelOptFp4Config(bool is_checkpoint_nvfp4_serialized,
                                     std::optional<std::string> kv_cache_quant_algo,
                                     std::optional<std::int64_t> group_size,
                                     std::vector<std::string> exclude_modules,
                                     PackedModulesMapping packed_modules_mapping, bool is_awq)
    : ModelOptQuantConfig(std::move(kv_cache_quant_algo), std::move(exclude_modules),
                          std::move(packed_modules_mapping)),
      is_checkpoint_nvfp4_serialized_(is_checkpoint_nvfp4_serialized),
      group_size_(group_size),
      is_awq_(is_awq) {}

std::int64_t ModelOptFp4Config::group_size() const {
  if (!group_size_) throw std::logic_error("ModelOptFp4Config has no group_size");
  return *group_size_;
}

namespace {

// The one group_size of the config, its quantization section and its groups.
std::int64_t common_group_size(const json::Value& config) {
  std::set<std::int64_t> sizes;
  const auto add = [&](const json::Value& object) {
    const auto* value = get_non_null(object, "group_size");
    if (value && value->is_number()) sizes.insert(value->integer());
  };
  add(config);
  if (const auto* section = get_non_null(config, "quantization"); section && section->is_object())
    add(*section);
  if (const auto* groups = get_non_null(config, "config_groups"); groups && groups->is_object())
    for (const auto& [_, group] : groups->object()) {
      if (!group.is_object()) continue;
      add(group);
      for (const auto& [__, sub] : group.object())
        if (sub.is_object()) add(sub);
    }
  if (sizes.empty()) throw std::invalid_argument("No group_size found in config.");
  if (sizes.size() > 1) throw std::invalid_argument("Inconsistent group_size values");
  return *sizes.begin();
}

}  // namespace

std::unique_ptr<ModelOptFp4Config> ModelOptFp4Config::from_config(const json::Value& config) {
  if (lower(get_string(config, "quant_method").value_or("")) == "fp8")
    not_ported("nvfp4_online (make_modelopt_fp4_online_config_from_fp8)", "modelopt_fp4");
  std::optional<std::string> kv_cache_quant_algo;
  std::optional<std::int64_t> group_size;
  std::vector<std::string> exclude_modules;
  bool have_exclude = true;
  auto quant_method = get_string(config, "quant_algo");
  if (quant_method) {
    kv_cache_quant_algo = flat_kv_cache_algo(config, true);
    if (const auto* value = get_non_null(config, "group_size")) group_size = value->integer();
    if (!group_size) {
      if (const auto* groups = get_non_null(config, "config_groups");
          groups && groups->is_object() && !groups->object().empty()) {
        const auto& first = groups->object().begin()->second;
        if (const auto* weights = get_non_null(first, "weights"))
          if (const auto* value = get_non_null(*weights, "group_size"))
            group_size = value->integer();
      }
    }
    if (!group_size && quant_method->find("NVFP4") != std::string::npos) group_size = 16;
    // config.get("ignore", config.get("modules_to_not_convert",
    // config.get("exclude_modules", []))): a present null is None.
    const json::Value* exclude = get(config, "ignore");
    if (!exclude) exclude = get(config, "modules_to_not_convert");
    if (!exclude) exclude = get(config, "exclude_modules");
    have_exclude = !exclude || !exclude->is_null();
    exclude_modules = string_list(exclude);
  } else {
    const auto& section = quantization_section(config);
    quant_method = get_string(section, "quant_algo");
    if (!quant_method)
      throw std::invalid_argument("Cannot find 'quant_algo' in the model's quantization config.");
    kv_cache_quant_algo = get_string(section, "kv_cache_quant_algo");
    if (!kv_cache_quant_algo || kv_cache_quant_algo->empty()) kv_cache_quant_algo = "auto";
    group_size = common_group_size(config);
    exclude_modules = string_list(get_non_null(section, "exclude_modules"));
  }
  static const std::set<std::string, std::less<>> kSupported{"FP8", "NVFP4", "NVFP4_AWQ",
                                                              "W4A16_NVFP4"};
  if (!kSupported.contains(*quant_method))
    throw std::invalid_argument(
        "ModelOpt supports only the FP8, NVFP4, NVFP4_AWQ and W4A16_NVFP4 quantizations; "
        "check the checkpoint's quantization config.");
  if (!group_size || !have_exclude)
    throw std::invalid_argument(
        "NVFP4 quantization requires group_size and exclude_modules specified in the "
        "quantization config");
  auto result = std::make_unique<ModelOptFp4Config>(
      quant_method->find("NVFP4") != std::string::npos, kv_cache_quant_algo, group_size,
      std::move(exclude_modules), packed_mapping(config),
      quant_method->find("AWQ") != std::string::npos);
  result->is_w4a16 = *quant_method == "W4A16_NVFP4";
  return result;
}

std::unique_ptr<LinearMethodBase> ModelOptFp4Config::get_quant_method(
    const LinearBase& layer, std::string_view prefix) const {
  if (layer.kind() == LayerKind::VocabParallelEmbedding) return nullptr;
  if (!is_checkpoint_nvfp4_serialized_) return std::make_unique<UnquantizedLinearMethod>();
  if (is_layer_skipped(prefix) || is_layer_excluded(prefix))
    return std::make_unique<UnquantizedLinearMethod>();
  if (is_w4a16) not_ported("ModelOptNvFp4A16LinearMethod", prefix);
  if (is_awq_)
    throw std::invalid_argument(
        "ModelOptFp4LinearMethod is not ported for NVFP4_AWQ checkpoints (pre_quant_scale; "
        "needed for " + std::string(prefix) + ")");
  const auto backend = resolve_fp4_gemm_backend(
      linear_backend_ == "auto" ? fp4_gemm_backend() : linear_backend_, device_capability(layer.device()));
  if (backend == "marlin") return std::make_unique<ModelOptFp4MarlinLinearMethod>(*this);
  if (backend != "flashinfer_cutlass" && backend != "flashinfer_cutedsl")
    throw std::invalid_argument("ModelOpt NVFP4 linear package not implemented: " + backend);
  return std::make_unique<ModelOptFp4LinearMethod>(*this, backend);
}

// --- ModelOptMixedPrecisionConfig -------------------------------------------

ModelOptMixedPrecisionConfig::ModelOptMixedPrecisionConfig(
    std::optional<std::string> kv_cache_quant_algo, std::vector<std::string> exclude_modules,
    PackedModulesMapping packed_modules_mapping,
    std::map<std::string, std::string, std::less<>> quantized_layers, std::int64_t group_size,
    std::int64_t fp8_block_size)
    : ModelOptQuantConfig(kv_cache_quant_algo, std::move(exclude_modules),
                          packed_modules_mapping),
      quantized_layers_(std::move(quantized_layers)),
      fp8_block_size_(fp8_block_size),
      fp8_config_(std::make_unique<ModelOptFp8Config>(true, kv_cache_quant_algo,
                                                      std::vector<std::string>{},
                                                      packed_modules_mapping)),
      nvfp4_config_(std::make_unique<ModelOptFp4Config>(true, kv_cache_quant_algo, group_size,
                                                        std::vector<std::string>{},
                                                        packed_modules_mapping)) {}

std::unique_ptr<ModelOptMixedPrecisionConfig> ModelOptMixedPrecisionConfig::from_config(
    const json::Value& config) {
  std::optional<std::string> kv_cache_quant_algo;
  const json::Value* exclude = nullptr;
  const json::Value* layers = nullptr;
  auto quant_algo = get_string(config, "quant_algo");
  if (quant_algo) {
    const auto* scheme = get_non_null(config, "kv_cache_scheme");
    if (scheme && scheme->is_object()) {
      const auto type = get_string(*scheme, "type");
      const auto* bits = get_non_null(*scheme, "num_bits");
      const auto num_bits = bits && bits->is_number() ? bits->integer() : -1;
      kv_cache_quant_algo = type == "float" && num_bits == 8   ? "FP8"
                            : type == "float" && num_bits == 4 ? "NVFP4"
                                                               : "auto";
    } else {
      kv_cache_quant_algo = get_string(config, "kv_cache_quant_algo");
    }
    exclude = get_non_null(config, "ignore");
    if (!exclude) exclude = get_non_null(config, "exclude_modules");
    layers = get_non_null(config, "quantized_layers");
  } else {
    const auto& section = quantization_section(config);
    quant_algo = get_string(section, "quant_algo");
    kv_cache_quant_algo = get_string(section, "kv_cache_quant_algo");
    exclude = get_non_null(section, "exclude_modules");
    layers = get_non_null(section, "quantized_layers");
  }
  if (quant_algo != "MIXED_PRECISION")
    throw std::invalid_argument(
        "ModelOptMixedPrecisionConfig only supports MIXED_PRECISION checkpoints.");
  if (!layers || !layers->is_object() || layers->object().empty())
    throw std::invalid_argument(
        "MIXED_PRECISION quantization requires a non-empty quantized_layers map.");
  std::map<std::string, std::string, std::less<>> quantized_layers;
  std::optional<std::int64_t> group_size;
  std::set<std::int64_t> block_sizes;
  for (const auto& [prefix, info] : layers->object()) {
    const auto algo = upper(get_string(info, "quant_algo").value_or(""));
    quantized_layers.emplace(prefix, algo);
    const auto* size = get_non_null(info, "group_size");
    if (!group_size && (algo == "NVFP4" || algo == "W4A16_NVFP4"))
      group_size = size ? size->integer() : 16;
    if (algo == "FP8_PB_WO" || algo == "FP8_BLOCK_SCALES")
      block_sizes.insert(size ? size->integer() : 128);
  }
  if (block_sizes.size() > 1)
    throw std::invalid_argument(
        "MIXED_PRECISION currently requires all block-FP8 layers to use one group_size");
  return std::unique_ptr<ModelOptMixedPrecisionConfig>(new ModelOptMixedPrecisionConfig(
      kv_cache_quant_algo, string_list(exclude), packed_mapping(config),
      std::move(quantized_layers), group_size.value_or(16),
      block_sizes.empty() ? 128 : *block_sizes.begin()));
}

void ModelOptMixedPrecisionConfig::apply_weight_name_mapper(const WeightsMapper& mapper) {
  ModelOptQuantConfig::apply_weight_name_mapper(mapper);
  decltype(quantized_layers_) mapped;
  for (const auto& [name, algo] : quantized_layers_)
    if (auto key = mapper.map_name(name)) mapped[*key] = algo;
  quantized_layers_ = std::move(mapped);
}

std::optional<std::string> ModelOptMixedPrecisionConfig::resolve_quant_algo(
    std::string_view prefix) const {
  for (const auto& candidate : prefix_candidates(prefix))
    if (const auto found = quantized_layers_.find(candidate); found != quantized_layers_.end())
      return found->second;
  const auto proj_name = last_part(prefix);
  if (const auto shards = packed_modules_mapping_.find(proj_name);
      shards != packed_modules_mapping_.end()) {
    std::set<std::string> algos;
    const auto dot = prefix.rfind('.');
    const auto base = std::string(dot == std::string_view::npos ? prefix : prefix.substr(0, dot));
    for (const auto& base_candidate : prefix_candidates(base))
      for (const auto& shard : shards->second)
        if (const auto found = quantized_layers_.find(base_candidate + "." + shard);
            found != quantized_layers_.end())
          algos.insert(found->second);
    if (algos.size() == 1) return *algos.begin();
    if (algos.size() > 1)
      throw std::invalid_argument("Mixed quant_algo within fused layer " + std::string(prefix) +
                                  ". All shards must use the same quantization.");
  }
  for (const auto& candidate : prefix_candidates(prefix)) {
    const auto prefix_dot = candidate + ".";
    for (const auto& [key, algo] : quantized_layers_)
      if (key.starts_with(prefix_dot)) return algo;
  }
  return std::nullopt;
}

std::unique_ptr<LinearMethodBase> ModelOptMixedPrecisionConfig::get_quant_method(
    const LinearBase& layer, std::string_view prefix) const {
  const auto quant_algo = resolve_quant_algo(prefix);
  const bool skipped = is_layer_skipped(prefix) || is_layer_excluded(prefix);
  if (layer.kind() == LayerKind::VocabParallelEmbedding) {
    if (!skipped && quant_algo == "NVFP4") not_ported("ModelOptNvFp4EmbeddingMethod", prefix);
    return nullptr;
  }
  if (skipped) return std::make_unique<UnquantizedLinearMethod>();
  if (quant_algo == "FP8") return std::make_unique<ModelOptFp8LinearMethod>(*fp8_config_);
  if (quant_algo == "FP8_PB_WO" || quant_algo == "FP8_BLOCK_SCALES" || quant_algo == "MXFP8")
    not_ported("Fp8LinearMethod", prefix);
  if (quant_algo == "NVFP4") return nvfp4_config_->get_quant_method(layer, prefix);
  if (quant_algo == "W4A16_NVFP4") not_ported("ModelOptNvFp4A16LinearMethod", prefix);
  return std::make_unique<UnquantizedLinearMethod>();
}

// --- ModelOpt linear methods -----------------------------------------------

namespace {

std::int64_t sum(const std::vector<std::int64_t>& sizes) {
  return std::accumulate(sizes.begin(), sizes.end(), std::int64_t{0});
}

// One fp32 scale per shard, filled with `fill_value` when given.
std::unique_ptr<PerTensorScaleParameter> per_tensor_scale(LinearBase& layer,
                                                          std::int64_t shards,
                                                          std::optional<float> fill_value,
                                                          bool needs_scalar_to_array) {
  const auto options = at::TensorOptions().device(layer.device()).dtype(at::kFloat);
  auto scale = std::make_unique<PerTensorScaleParameter>(
      fill_value ? at::full({shards}, *fill_value, options) : at::empty({shards}, options),
      layer.method_weight_loader());
  scale->has_initial_value = fill_value.has_value();
  scale->needs_scalar_to_array = needs_scalar_to_array;
  return scale;
}

void set_partition_attributes(LinearBase& layer, std::int64_t input_size_per_partition,
                              const std::vector<std::int64_t>& output_partition_sizes) {
  layer.logical_widths = output_partition_sizes;
  layer.input_size_per_partition = input_size_per_partition;
  layer.output_size_per_partition = sum(output_partition_sizes);
}

void require_kernels(const LinearBase& layer) {
  if (!layer.kernels() || !layer.tuning())
    throw std::logic_error(layer.prefix() +
                           ": a quantized linear method needs the kernel package and tuning");
}

void reject_bias(const LinearBase& layer, const std::optional<at::Tensor>& bias) {
  if (bias) throw std::invalid_argument(layer.prefix() + ": ModelOpt linears with a bias are not ported");
}

}  // namespace

ModelOptFp8LinearMethod::ModelOptFp8LinearMethod(const ModelOptFp8Config& quant_config)
    : quant_config_(quant_config) {}

ModelOptFp8LinearMethod::~ModelOptFp8LinearMethod() = default;

void ModelOptFp8LinearMethod::create_weights(
    LinearBase& layer, std::int64_t input_size_per_partition,
    const std::vector<std::int64_t>& output_partition_sizes, std::int64_t, std::int64_t,
    at::ScalarType) {
  if (!quant_config_.is_checkpoint_fp8_serialized())
    not_ported("ModelOptFp8LinearMethod without an FP8-serialized checkpoint", layer.prefix());
  set_partition_attributes(layer, input_size_per_partition, output_partition_sizes);
  layer.register_parameter(
      "weight", std::make_unique<ModelWeightParameter>(
                    at::empty({layer.output_size_per_partition, input_size_per_partition},
                              at::TensorOptions().device(layer.device()).dtype(at::kFloat8_e4m3fn)),
                    1, 0, layer.method_weight_loader()));
  const auto shards = static_cast<std::int64_t>(output_partition_sizes.size());
  for (const char* name : {"weight_scale", "input_scale"})
    layer.register_parameter(name, per_tensor_scale(layer, shards,
                                                    std::numeric_limits<float>::lowest(), true));
}

void ModelOptFp8LinearMethod::process_weights_after_loading(LinearBase& layer) {
  require_kernels(layer);
  linear_ = std::make_unique<ModelOptFp8Linear>(
      layer.param("weight").data, layer.param("weight_scale").data,
      layer.param("input_scale").data, layer.logical_widths, *layer.kernels(), *layer.tuning(),
      layer.device());
}

at::Tensor ModelOptFp8LinearMethod::apply(const LinearBase& layer, const at::Tensor& x,
                                          const std::optional<at::Tensor>& bias) const {
  reject_bias(layer, bias);
  return linear().forward(x);
}

const ModelOptFp8Linear& ModelOptFp8LinearMethod::linear() const {
  if (!linear_) throw std::logic_error("ModelOptFp8LinearMethod: weights are not processed");
  return *linear_;
}

void ModelOptFp4Config::set_linear_backend(std::string backend) {
  if (backend != "marlin" && backend != "flashinfer_cutlass" && backend != "flashinfer_cutedsl")
    throw std::invalid_argument("ModelOpt NVFP4 linear backend not implemented: " + backend);
  linear_backend_ = std::move(backend);
}

ModelOptFp4LinearMethod::ModelOptFp4LinearMethod(const ModelOptFp4Config& quant_config,
                                                 std::string backend)
    : quant_config_(quant_config), backend_(std::move(backend)) {}

ModelOptFp4LinearMethod::~ModelOptFp4LinearMethod() = default;

void ModelOptFp4LinearMethod::create_weights(
    LinearBase& layer, std::int64_t input_size_per_partition,
    const std::vector<std::int64_t>& output_partition_sizes, std::int64_t, std::int64_t,
    at::ScalarType) {
  if (!quant_config_.is_checkpoint_nvfp4_serialized())
    throw std::invalid_argument(
        "NVFP4 quantization was selected,  dynamic quantization is not supported.");
  set_partition_attributes(layer, input_size_per_partition, output_partition_sizes);
  if (input_size_per_partition % 16 != 0)
    throw std::invalid_argument("Unsupported model when in features size is not multiple of 16");
  const auto rows = layer.output_size_per_partition;
  const auto loader = layer.method_weight_loader();
  const auto options = at::TensorOptions().device(layer.device());
  layer.register_parameter("weight", std::make_unique<ModelWeightParameter>(
                                         at::empty({rows, input_size_per_partition / 2},
                                                   options.dtype(at::kByte)),
                                         1, 0, loader));
  const auto shards = static_cast<std::int64_t>(output_partition_sizes.size());
  layer.register_parameter("input_scale", per_tensor_scale(layer, shards, 1.0F, true));
  layer.register_parameter("weight_scale_2", per_tensor_scale(layer, shards, std::nullopt, true));
  layer.register_parameter(
      "weight_scale",
      std::make_unique<ModelWeightParameter>(
          at::empty({rows, input_size_per_partition / quant_config_.group_size()},
                    options.dtype(at::kFloat8_e4m3fn)),
          1, 0, loader));
}

void ModelOptFp4LinearMethod::process_weights_after_loading(LinearBase& layer) {
  require_kernels(layer);
  auto& weight_scale = layer.param("weight_scale");
  linear_ = std::make_unique<ModelOptFp4Linear>(
      layer.param("weight").data, weight_scale.data, layer.param("weight_scale_2").data,
      layer.param("input_scale").data, *layer.kernels(), *layer.tuning(), layer.device(),
      backend_);
  // alias_or_bind_derived_param: weight_scale becomes the swizzled scales,
  // written into the loaded storage unless padding changed the shape (then
  // the checkpoint-layout copy is released).
  weight_scale.data = linear_->weight_scale();
}

at::Tensor ModelOptFp4LinearMethod::apply(const LinearBase& layer, const at::Tensor& x,
                                          const std::optional<at::Tensor>& bias) const {
  reject_bias(layer, bias);
  return linear().forward(x);
}

const ModelOptFp4Linear& ModelOptFp4LinearMethod::linear() const {
  if (!linear_) throw std::logic_error("ModelOptFp4LinearMethod: weights are not processed");
  return *linear_;
}

void ModelOptFp4MarlinLinearMethod::process_weights_after_loading(LinearBase& layer) {
  if (layer.bias()) throw std::invalid_argument(layer.prefix() + ": NVFP4 Marlin bias preprocessing is not installed");
  if (!layer.kernels()) throw std::logic_error(layer.prefix() + ": Marlin processing needs the kernel package");
  const auto input_scale = layer.param("input_scale").data.max().to(at::kFloat);
  const auto weight_scale = layer.param("weight_scale_2").data.max().to(at::kFloat);
  layer.register_parameter("alpha", std::make_unique<Parameter>(input_scale * weight_scale));
  layer.register_parameter("input_scale_inv", std::make_unique<Parameter>(1 / input_scale));
  layer.register_parameter("input_global_scale", std::make_unique<Parameter>(input_scale));
  marlin_ = prepare_nvfp4_marlin(layer.param("weight").data,
      layer.param("weight_scale").data, weight_scale,
      layer.params_dtype(), config_.group_size(), *layer.kernels());
  layer.param("weight").data = marlin_->weight;
  layer.param("weight_scale").data = marlin_->scales;
}

at::Tensor ModelOptFp4MarlinLinearMethod::apply(const LinearBase& layer, const at::Tensor& input,
                                              const std::optional<at::Tensor>& bias) const {
  return apply_nvfp4_marlin(input, marlin_weights(), layer.output_size_per_partition,
      layer.input_size_per_partition, bias, *layer.kernels());
}

const Nvfp4MarlinWeights& ModelOptFp4MarlinLinearMethod::marlin_weights() const {
  if (!marlin_) throw std::logic_error("ModelOptFp4LinearMethod: Marlin weights are not processed");
  return *marlin_;
}

}  // namespace qvac_grid
