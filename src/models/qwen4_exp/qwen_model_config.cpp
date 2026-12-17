#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac_grid {
namespace {

using Object = json::Value::Object;

std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("Could not open " + path.string());
  const std::streamsize size = input.tellg();
  if (size < 0) {
    throw std::runtime_error("Could not determine the size of " + path.string());
  }
  std::string result(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(result.data(), size)) {
    throw std::runtime_error("Could not read " + path.string());
  }
  return result;
}

const json::Value* optional(const Object& object, std::string_view key) {
  const auto found = object.find(key);
  return found == object.end() ? nullptr : &found->second;
}

const json::Value& required(const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr) {
    throw std::runtime_error(
        "Qwen config is missing required field: " + std::string(key));
  }
  return *value;
}

std::string required_string(const Object& object, std::string_view key) {
  return required(object, key).string();
}

std::string string_or(
    const Object& object,
    std::string_view key,
    std::string fallback) {
  const auto* value = optional(object, key);
  return value == nullptr ? std::move(fallback) : value->string();
}

std::int64_t required_integer(const Object& object, std::string_view key) {
  return required(object, key).integer();
}

std::int64_t integer_or(
    const Object& object,
    std::string_view key,
    std::int64_t fallback) {
  const auto* value = optional(object, key);
  return value == nullptr ? fallback : value->integer();
}

double required_number(const Object& object, std::string_view key) {
  return required(object, key).number();
}

double number_or(const Object& object, std::string_view key, double fallback) {
  const auto* value = optional(object, key);
  return value == nullptr ? fallback : value->number();
}

bool boolean_or(const Object& object, std::string_view key, bool fallback) {
  const auto* value = optional(object, key);
  return value == nullptr ? fallback : value->boolean();
}

std::vector<std::int64_t> integer_array_or_empty(
    const Object& object,
    std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr) return {};
  std::vector<std::int64_t> result;
  result.reserve(value->array().size());
  for (const auto& item : value->array()) result.push_back(item.integer());
  return result;
}

std::vector<std::int64_t> integer_or_array(
    const Object& object,
    std::string_view key) {
  const auto& value = required(object, key);
  if (!value.is_array()) return {value.integer()};
  std::vector<std::int64_t> result;
  result.reserve(value.array().size());
  for (const auto& item : value.array()) {
    if (!item.is_null()) result.push_back(item.integer());
  }
  if (result.empty()) {
    throw std::runtime_error(
        "Qwen config field must contain at least one token ID: " +
        std::string(key));
  }
  return result;
}

std::vector<std::string> string_array(
    const Object& object,
    std::string_view key) {
  const auto& values = required(object, key).array();
  std::vector<std::string> result;
  result.reserve(values.size());
  for (const auto& item : values) result.push_back(item.string());
  return result;
}

[[noreturn]] void incompatible(
    std::string_view field,
    const std::string& actual,
    const std::string& supported) {
  throw std::runtime_error(
      "Unsupported Qwen4Exp AOT configuration: " + std::string(field) +
      "=" + actual + "; packaged kernels require " +
      std::string(field) + "=" + supported);
}

void require_equal(
    std::string_view field,
    std::int64_t actual,
    std::int64_t supported) {
  if (actual != supported) {
    incompatible(field, std::to_string(actual), std::to_string(supported));
  }
}

void require_equal(
    std::string_view field,
    const std::string& actual,
    std::string_view supported) {
  if (actual != supported) incompatible(field, actual, std::string(supported));
}

void require_close(std::string_view field, double actual, double supported) {
  if (std::abs(actual - supported) > std::abs(supported) * 1.0e-9 + 1.0e-12) {
    incompatible(field, std::to_string(actual), std::to_string(supported));
  }
}

}  // namespace

void require_qwen_tensor_parallel_size(std::int64_t tensor_parallel_size) {
  if (tensor_parallel_size <= 0)
    throw std::invalid_argument("Qwen4Exp requires a positive --tp-size (got " +
                                std::to_string(tensor_parallel_size) + ")");
}

QwenModelConfig QwenModelConfig::from_json(std::string_view contents) {
  const json::Value root_value = json::parse(contents);
  const Object& root = root_value.object();
  const Object* text = &root;
  const json::Value* nested_text = optional(root, "text_config");
  if (nested_text != nullptr) {
    text = &nested_text->object();
  }

  QwenModelConfig result;
  result.model_type = required_string(root, "model_type");
  // A legacy config keeps the text attributes at the top level (no
  // text_config); they still form a qwen4_exp_text config even though the
  // serialized root model_type stays qwen4_exp.
  result.text_model_type = nested_text == nullptr
                               ? "qwen4_exp_text"
                               : string_or(*text, "model_type", "qwen4_exp_text");
  result.dtype = string_or(*text, "dtype", string_or(*text, "torch_dtype", ""));
  result.hidden_act = required_string(*text, "hidden_act");
  result.output_gate_type = required_string(*text, "output_gate_type");
  result.mamba_ssm_dtype =
      string_or(*text, "mamba_ssm_dtype", "float32");
  result.attention_bias = boolean_or(*text, "attention_bias", false);
  result.tie_word_embeddings = boolean_or(
      *text,
      "tie_word_embeddings",
      boolean_or(root, "tie_word_embeddings", false));
  result.norm_topk_prob = boolean_or(*text, "norm_topk_prob", true);

  result.vocab_size = required_integer(*text, "vocab_size");
  result.hidden_size = required_integer(*text, "hidden_size");
  result.num_hidden_layers = required_integer(*text, "num_hidden_layers");
  result.max_position_embeddings =
      required_integer(*text, "max_position_embeddings");
  result.eos_token_ids = integer_or_array(*text, "eos_token_id");
  result.eos_token_id = result.eos_token_ids.front();

  result.hc_count = integer_or(*text, "hc_count", 4);
  result.hc_lowrank = integer_or(*text, "hc_lowrank", 320);
  result.rms_norm_eps = required_number(*text, "rms_norm_eps");

  result.num_attention_heads = required_integer(*text, "num_attention_heads");
  result.num_key_value_heads = required_integer(*text, "num_key_value_heads");
  result.head_dim = required_integer(*text, "head_dim");
  result.partial_rotary_factor =
      number_or(*text, "partial_rotary_factor", 0.25);
  result.rope_theta = number_or(*text, "rope_theta", 0.0);
  if (const auto* rope = optional(*text, "rope_parameters")) {
    result.rope_theta =
        number_or(rope->object(), "rope_theta", result.rope_theta);
    result.partial_rotary_factor = number_or(
        rope->object(), "partial_rotary_factor", result.partial_rotary_factor);
    result.mrope_interleaved =
        boolean_or(rope->object(), "mrope_interleaved", false);
    result.mrope_section =
        integer_array_or_empty(rope->object(), "mrope_section");
  }

  result.linear_conv_kernel_dim =
      required_integer(*text, "linear_conv_kernel_dim");
  result.linear_key_head_dim =
      required_integer(*text, "linear_key_head_dim");
  result.linear_value_head_dim =
      required_integer(*text, "linear_value_head_dim");
  result.linear_num_key_heads =
      required_integer(*text, "linear_num_key_heads");
  result.linear_num_value_heads =
      required_integer(*text, "linear_num_value_heads");

  result.num_experts = required_integer(*text, "num_experts");
  result.num_experts_per_tok =
      required_integer(*text, "num_experts_per_tok");
  result.moe_intermediate_size =
      required_integer(*text, "moe_intermediate_size");
  result.shared_expert_intermediate_size =
      required_integer(*text, "shared_expert_intermediate_size");

  result.indexer_budget = required_integer(*text, "indexer_budget");
  result.indexer_compress_ratio =
      required_integer(*text, "indexer_compress_ratio");
  result.indexer_head_dim = required_integer(*text, "indexer_head_dim");
  result.indexer_kv_heads = required_integer(*text, "indexer_kv_heads");
  result.indexer_n_heads = required_integer(*text, "indexer_n_heads");

  result.ngram_size = integer_or(*text, "ngram_size", 3);
  result.heads_per_ngram = integer_or(*text, "heads_per_ngram", 8);
  result.ple_embed_dim =
      integer_or(*text, "ple_embed_dim", result.hidden_size);
  result.ple_conv_kernel_size =
      integer_or(*text, "ple_conv_kernel_size", 4);
  result.ngram_vocab_size_base =
      integer_or(*text, "ngram_vocab_size_base", 20000000);
  result.make_ngram_vocab_size_divisible_by =
      integer_or(*text, "make_ngram_vocab_size_divisible_by", 128);
  result.split_ngram_parts = integer_or(*text, "split_ngram_parts", 128);
  result.ple_layer_ids = integer_array_or_empty(*text, "ple_layer_ids");

  if (optional(*text, "layer_types") != nullptr) {
    result.layer_types = string_array(*text, "layer_types");
  } else if (optional(*text, "layers_block_type") != nullptr) {
    result.layer_types = string_array(*text, "layers_block_type");
  } else {
    const std::int64_t interval =
        required_integer(*text, "full_attention_interval");
    if (interval <= 0) {
      throw std::runtime_error("full_attention_interval must be positive");
    }
    result.layer_types.reserve(result.num_hidden_layers);
    for (std::int64_t layer = 0; layer < result.num_hidden_layers; ++layer) {
      result.layer_types.push_back(
          (layer + 1) % interval == 0 ? "full_attention"
                                      : "linear_attention");
    }
  }

  if (const auto* quantization = optional(root, "quantization_config")) {
    const Object& quant = quantization->object();
    result.quant_method = string_or(quant, "quant_method", "");
    result.fp8_weight_block_size =
        integer_array_or_empty(quant, "weight_block_size");
    if (result.quant_method == "modelopt") {
      // ModelOpt MIXED_PRECISION exports describe each quantized module in
      // quantized_layers; the routed experts decide the packaged MoE path.
      if (const auto* layers = optional(quant, "quantized_layers")) {
        for (const auto& [name, value] : layers->object()) {
          constexpr std::string_view kSuffix = ".mlp.experts";
          if (name.rfind("mtp.", 0) == 0 || name.size() < kSuffix.size() ||
              name.compare(name.size() - kSuffix.size(), kSuffix.size(),
                           kSuffix) != 0) {
            continue;
          }
          const Object& entry = value.object();
          if (string_or(entry, "quant_algo", "") == "NVFP4") {
            result.expert_quantization =
                QwenExpertQuantization::Nvfp4Group16;
            result.nvfp4_group_size = integer_or(entry, "group_size", 16);
            break;
          }
        }
      }
      if (result.expert_quantization != QwenExpertQuantization::Nvfp4Group16 &&
          string_or(quant, "quant_algo", "") == "NVFP4") {
        result.expert_quantization = QwenExpertQuantization::Nvfp4Group16;
        result.nvfp4_group_size = integer_or(quant, "group_size", 16);
      }
    }
  }

  result.validate();
  return result;
}

const char* to_string(QwenExpertQuantization quantization) {
  switch (quantization) {
    case QwenExpertQuantization::Fp8Block128:
      return "fp8-block128";
    case QwenExpertQuantization::Nvfp4Group16:
      return "nvfp4-group16";
  }
  return "unknown";
}

QwenModelConfig QwenModelConfig::from_model_directory(
    const std::filesystem::path& model_directory) {
  return from_json(read_file(model_directory / "config.json"));
}

bool QwenModelConfig::layer_uses_qsa(std::int64_t zero_based_layer) const {
  if (zero_based_layer < 0 || zero_based_layer >= num_hidden_layers) {
    throw std::out_of_range("Qwen layer index is out of range");
  }
  const std::string& type = layer_types.at(zero_based_layer);
  return type == "attention" || type == "full_attention" ||
         type == "qwen_sparse_attention";
}

bool QwenModelConfig::layer_has_ple(std::int64_t zero_based_layer) const {
  if (zero_based_layer < 0 || zero_based_layer >= num_hidden_layers) {
    throw std::out_of_range("Qwen layer index is out of range");
  }
  return std::find(
             ple_layer_ids.begin(),
             ple_layer_ids.end(),
             zero_based_layer + 1) != ple_layer_ids.end();
}

GatedDeltaConfig QwenModelConfig::gated_delta_config() const {
  return {linear_num_key_heads, linear_num_value_heads, linear_key_head_dim,
          linear_value_head_dim, linear_conv_kernel_dim, rms_norm_eps,
          output_gate_type, hidden_size};
}

void QwenModelConfig::validate() const {
  if (model_type != "qwen4_exp" || text_model_type != "qwen4_exp_text") {
    throw std::runtime_error(
        "Unsupported model type: expected qwen4_exp/qwen4_exp_text, got " +
        model_type + "/" + text_model_type);
  }
  if (vocab_size <= 0 || hidden_size <= 0 || num_hidden_layers <= 0 ||
      max_position_embeddings <= 0 || eos_token_ids.empty() ||
      eos_token_id < 0 || eos_token_id >= vocab_size || hc_count <= 1 ||
      hc_lowrank <= 0 ||
      num_attention_heads <= 0 || num_key_value_heads <= 0 || head_dim <= 0 ||
      linear_conv_kernel_dim <= 0 || linear_key_head_dim <= 0 ||
      linear_value_head_dim <= 0 || linear_num_key_heads <= 0 ||
      linear_num_value_heads <= 0 || num_experts <= 0 ||
      num_experts_per_tok <= 0 || num_experts_per_tok > num_experts ||
      moe_intermediate_size <= 0 || shared_expert_intermediate_size <= 0 ||
      indexer_budget <= 0 || indexer_compress_ratio <= 0 ||
      indexer_head_dim <= 0 || indexer_kv_heads <= 0 ||
      indexer_n_heads <= 0 || ngram_size < 2 || heads_per_ngram <= 0 ||
      ple_embed_dim <= 0 || ple_conv_kernel_size <= 0 ||
      ple_embed_dim % ((ngram_size - 1) * heads_per_ngram) != 0) {
    throw std::runtime_error("Qwen config contains invalid model dimensions");
  }
  for (const std::int64_t token : eos_token_ids) {
    if (token < 0 || token >= vocab_size) {
      throw std::runtime_error("Qwen config contains an invalid EOS token ID");
    }
  }
  if (layer_types.size() != static_cast<std::size_t>(num_hidden_layers)) {
    throw std::runtime_error(
        "layer_types length " + std::to_string(layer_types.size()) +
        " does not match num_hidden_layers " +
        std::to_string(num_hidden_layers));
  }
  for (std::size_t layer = 0; layer < layer_types.size(); ++layer) {
    const std::string& type = layer_types[layer];
    if (type != "linear_attention" && type != "attention" &&
        type != "full_attention" && type != "qwen_sparse_attention") {
      throw std::runtime_error(
          "Unsupported Qwen layer type at index " + std::to_string(layer) +
          ": " + type);
    }
  }
  std::vector<std::int64_t> unique_ple = ple_layer_ids;
  std::sort(unique_ple.begin(), unique_ple.end());
  if (std::adjacent_find(unique_ple.begin(), unique_ple.end()) !=
      unique_ple.end()) {
    throw std::runtime_error("ple_layer_ids contains duplicate entries");
  }
  for (const std::int64_t layer : ple_layer_ids) {
    if (layer <= 0 || layer > num_hidden_layers) {
      throw std::runtime_error(
          "PLE layer ID is outside the one-based layer range: " +
          std::to_string(layer));
    }
  }
}

void QwenModelConfig::validate_runtime_compatibility(
    std::int64_t tensor_parallel_size,
    std::int64_t max_sequence_length,
    std::int64_t layer_limit) const {
  require_qwen_tensor_parallel_size(tensor_parallel_size);
  validate();
  if (max_sequence_length <= 0 ||
      max_sequence_length > max_position_embeddings) {
    throw std::runtime_error(
        "Requested sequence capacity " + std::to_string(max_sequence_length) +
        " exceeds config max_position_embeddings " +
        std::to_string(max_position_embeddings));
  }
  if (max_sequence_length > qwen_qsa_context_capacity) {
    throw std::runtime_error(
        "Requested sequence capacity " + std::to_string(max_sequence_length) +
        " exceeds the native QSA compact-cache limit " +
        std::to_string(qwen_qsa_context_capacity));
  }
  if (layer_limit < 0 || layer_limit > num_hidden_layers) {
    throw std::runtime_error(
        "Requested layer limit is outside [0, num_hidden_layers]");
  }
  require_equal("dtype", dtype, "bfloat16");
  require_equal("hidden_act", hidden_act, "silu");
  require_equal("output_gate_type", output_gate_type, "sigmoid");
  require_equal("mamba_ssm_dtype", mamba_ssm_dtype, "float32");
  if (attention_bias) incompatible("attention_bias", "true", "false");
  if (tie_word_embeddings) {
    incompatible("tie_word_embeddings", "true", "false");
  }
  if (!norm_topk_prob) incompatible("norm_topk_prob", "false", "true");
  require_equal("hidden_size", hidden_size, 2560);
  require_equal("vocab_size", vocab_size, 248320);
  require_equal("hc_count", hc_count, 4);
  require_equal("hc_lowrank", hc_lowrank, 320);
  require_close("rms_norm_eps", rms_norm_eps, 1.0e-6);

  require_equal("num_attention_heads", num_attention_heads, 24);
  require_equal("num_key_value_heads", num_key_value_heads, 2);
  require_equal("head_dim", head_dim, 256);
  require_close("partial_rotary_factor", partial_rotary_factor, 0.25);
  require_close("rope_theta", rope_theta, 10000000.0);
  if (!mrope_interleaved) {
    incompatible("mrope_interleaved", "false", "true");
  }
  if (mrope_section != std::vector<std::int64_t>({11, 11, 10})) {
    incompatible("mrope_section", "non-[11,11,10]", "[11,11,10]");
  }

  require_equal("linear_conv_kernel_dim", linear_conv_kernel_dim, 4);
  require_equal("linear_key_head_dim", linear_key_head_dim, 128);
  require_equal("linear_value_head_dim", linear_value_head_dim, 128);
  require_equal("linear_num_key_heads", linear_num_key_heads, 16);
  require_equal("linear_num_value_heads", linear_num_value_heads, 48);

  require_equal("num_experts", num_experts, 512);
  require_equal("num_experts_per_tok", num_experts_per_tok, 10);
  require_equal("moe_intermediate_size", moe_intermediate_size, 640);
  require_equal(
      "shared_expert_intermediate_size",
      shared_expert_intermediate_size,
      640);

  require_equal("indexer_budget", indexer_budget, 2048);
  require_equal("indexer_compress_ratio", indexer_compress_ratio, 4);
  require_equal("indexer_head_dim", indexer_head_dim, 128);
  require_equal("indexer_kv_heads", indexer_kv_heads, 1);
  require_equal("indexer_n_heads", indexer_n_heads, 4);

  if (ple_layer_ids.size() > 1) {
    incompatible(
        "ple_layer_ids count",
        std::to_string(ple_layer_ids.size()),
        "0 or 1");
  }
  require_equal("ngram_size", ngram_size, 3);
  require_equal("heads_per_ngram", heads_per_ngram, 8);
  require_equal("ple_embed_dim", ple_embed_dim, hidden_size);
  require_equal("ple_conv_kernel_size", ple_conv_kernel_size, 4);
  require_equal("ngram_vocab_size_base", ngram_vocab_size_base, 20000000);
  require_equal(
      "make_ngram_vocab_size_divisible_by",
      make_ngram_vocab_size_divisible_by,
      128);
  require_equal("split_ngram_parts", split_ngram_parts, 128);

  if (expert_quantization == QwenExpertQuantization::Nvfp4Group16) {
    require_equal("quant_method", quant_method, "modelopt");
    require_equal("nvfp4_group_size", nvfp4_group_size, 16);
  } else {
    require_equal("quant_method", quant_method, "fp8");
    if (fp8_weight_block_size != std::vector<std::int64_t>({128, 128})) {
      incompatible("weight_block_size", "non-[128,128]", "[128,128]");
    }
  }
  const bool kv_heads_shard =
      tensor_parallel_size >= num_key_value_heads
          ? tensor_parallel_size % num_key_value_heads == 0
          : num_key_value_heads % tensor_parallel_size == 0;
  if (vocab_size % tensor_parallel_size != 0 || !kv_heads_shard ||
      num_attention_heads % tensor_parallel_size != 0 ||
      linear_num_key_heads % tensor_parallel_size != 0 ||
      linear_num_value_heads % tensor_parallel_size != 0) {
    throw std::runtime_error(
        "Qwen dimensions are not divisible by tensor_parallel_size=" +
        std::to_string(tensor_parallel_size));
  }
}

}  // namespace qvac_grid
