#include "qvac_grid/models/qwen3_5/qwen3_5_config.h"

#include "qvac_grid/utils/json.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {

const json::Value* find(const json::Value::Object& object, std::string_view key) {
  const auto found = object.find(key);
  return found == object.end() || found->second.is_null() ? nullptr : &found->second;
}

void read(const json::Value::Object& object, std::string_view key,
          std::int64_t& value) {
  if (const auto* item = find(object, key)) value = item->integer();
}
void read(const json::Value::Object& object, std::string_view key, double& value) {
  if (const auto* item = find(object, key)) value = item->number();
}
void read(const json::Value::Object& object, std::string_view key, bool& value) {
  if (const auto* item = find(object, key)) value = item->boolean();
}
void read(const json::Value::Object& object, std::string_view key,
          std::string& value) {
  if (const auto* item = find(object, key)) value = item->string();
}

json::Value load_json(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot read " + path.string());
  std::ostringstream text;
  text << input.rdbuf();
  return json::parse(text.str());
}

void append_ids(const json::Value* value, std::vector<std::int64_t>& ids) {
  if (value == nullptr) return;
  auto add = [&](std::int64_t id) {
    for (auto existing : ids)
      if (existing == id) return;
    ids.push_back(id);
  };
  if (value->is_array()) {
    for (const auto& id : value->array()) add(id.integer());
  } else {
    add(value->integer());
  }
}

}  // namespace

bool Qwen3_5TextConfig::is_full_attention_layer(std::int64_t layer) const {
  return (layer + 1) % full_attention_interval == 0;
}

std::vector<std::int64_t> Qwen3_5TextConfig::full_attention_layer_ids() const {
  std::vector<std::int64_t> ids;
  for (std::int64_t layer = 0; layer < num_hidden_layers; ++layer)
    if (is_full_attention_layer(layer)) ids.push_back(layer);
  return ids;
}

std::vector<std::int64_t> Qwen3_5TextConfig::linear_attention_layer_ids() const {
  std::vector<std::int64_t> ids;
  for (std::int64_t layer = 0; layer < num_hidden_layers; ++layer)
    if (!is_full_attention_layer(layer)) ids.push_back(layer);
  return ids;
}

std::int64_t Qwen3_5TextConfig::rotary_dim() const {
  // get_rope(rotary_dim=head_dim, partial_rotary_factor=...) -> int(product).
  return static_cast<std::int64_t>(static_cast<double>(head_dim) *
                                   partial_rotary_factor);
}

Qwen3_5TextConfig Qwen3_5TextConfig::from_model_directory(
    const std::filesystem::path& model_directory) {
  const json::Value root_value = load_json(model_directory / "config.json");
  const auto& root = root_value.object();
  Qwen3_5TextConfig config;
  if (const auto* architectures = find(root, "architectures");
      architectures && !architectures->array().empty())
    config.architecture = architectures->array().front().string();
  // Qwen3_5Config nests the text model; Qwen3_5ForCausalLM checkpoints are
  // flat.
  const json::Value* nested = find(root, "text_config");
  const auto& text = nested ? nested->object() : root;

  read(text, "vocab_size", config.vocab_size);
  read(text, "hidden_size", config.hidden_size);
  read(text, "intermediate_size", config.intermediate_size);
  read(text, "num_hidden_layers", config.num_hidden_layers);
  read(text, "num_attention_heads", config.num_attention_heads);
  read(text, "num_key_value_heads", config.num_key_value_heads);
  read(text, "head_dim", config.head_dim);
  read(text, "hidden_act", config.hidden_act);
  if (const auto* gate = find(text, "output_gate_type"))
    config.output_gate_type = gate->string();
  read(text, "max_position_embeddings", config.max_position_embeddings);
  read(text, "rms_norm_eps", config.rms_norm_eps);
  if (text.contains("final_logit_softcapping") && !text.at("final_logit_softcapping").is_null())
    config.final_logit_softcapping = text.at("final_logit_softcapping").number();
  if (text.contains("logit_scale") && !text.at("logit_scale").is_null())
    config.logit_scale = text.at("logit_scale").number();
  read(text, "attention_bias", config.attention_bias);
  read(text, "attn_output_gate", config.attn_output_gate);
  read(text, "full_attention_interval", config.full_attention_interval);
  read(text, "linear_conv_kernel_dim", config.linear_conv_kernel_dim);
  read(text, "linear_key_head_dim", config.linear_key_head_dim);
  read(text, "linear_value_head_dim", config.linear_value_head_dim);
  read(text, "linear_num_key_heads", config.linear_num_key_heads);
  read(text, "linear_num_value_heads", config.linear_num_value_heads);
  read(text, "mamba_ssm_dtype", config.mamba_ssm_dtype);
  read(text, "mtp_num_hidden_layers", config.mtp_num_hidden_layers);
  read(text, "num_nextn_predict_layers", config.num_nextn_predict_layers);
  // Qwen3_5Config passes tie_word_embeddings at the top level.
  read(text, "tie_word_embeddings", config.tie_word_embeddings);
  if (nested) read(root, "tie_word_embeddings", config.tie_word_embeddings);

  // Qwen3_5TextConfig: rope_parameters stands in for rope_scaling; theta and
  // the partial factor live there in this format.
  read(text, "rope_theta", config.rope_theta);
  read(text, "partial_rotary_factor", config.partial_rotary_factor);
  const json::Value* rope = find(text, "rope_parameters");
  if (rope == nullptr) rope = find(text, "rope_scaling");
  if (rope != nullptr && !rope->is_null()) {
    const auto& parameters = rope->object();
    // Qwen3_5AttentionDecoderLayer treats a dictionary without a scaling
    // type as no scaling. The shared factory itself still rejects it.
    if (parameters.contains("rope_type") || parameters.contains("type"))
      config.rope_scaling = *rope;
    read(parameters, "rope_theta", config.rope_theta);
    read(parameters, "partial_rotary_factor", config.partial_rotary_factor);
    read(parameters, "mrope_interleaved", config.mrope_interleaved);
    if (const auto* section = find(parameters, "mrope_section"))
      for (const auto& value : section->array())
        config.mrope_section.push_back(value.integer());
  }

  // language_model_only disables multimodal position generation, while the
  // attention layer retains the checkpoint's rotary configuration.
  const auto* language_only = find(root, "language_model_only");
  config.is_mrope_enabled = !(language_only && language_only->boolean()) &&
                            rope && !rope->is_null() &&
                            rope->object().contains("mrope_section");

  append_ids(find(text, "eos_token_id"), config.eos_token_ids);
  append_ids(find(root, "eos_token_id"), config.eos_token_ids);
  config.validate();
  return config;
}

void Qwen3_5TextConfig::validate() const {
  auto require = [](bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("Qwen3.5 config: " + message);
  };
  require(full_attention_interval > 0, "full_attention_interval must be positive");
  require(num_hidden_layers > 0 && hidden_size > 0 && vocab_size > 0,
          "layer, hidden and vocab sizes must be positive");
  require(num_attention_heads > 0 && num_key_value_heads > 0 &&
              num_attention_heads % num_key_value_heads == 0,
          "attention heads must be a multiple of KV heads");
  require(linear_num_key_heads > 0 &&
              linear_num_value_heads % linear_num_key_heads == 0,
          "GDN value heads must be a multiple of key heads");
  require(rotary_dim() > 0 && rotary_dim() <= head_dim && rotary_dim() % 2 == 0,
          "rotary dimension must be even and at most head_dim");
  require(!output_gate_type || *output_gate_type == "swish" ||
              *output_gate_type == "sigmoid",
          "output_gate_type must be swish or sigmoid");
  require(mamba_ssm_dtype == "float32" || mamba_ssm_dtype == "bfloat16" ||
              mamba_ssm_dtype == "float16",
          "unsupported mamba_ssm_dtype " + mamba_ssm_dtype);
  // MRotaryEmbedding normalizes and validates its sections at construction.
}

void Qwen3_5TextConfig::validate_tensor_parallel_size(std::int64_t tp_size) const {
  validate();
  const auto divisible = [&](std::int64_t value, const char* name) {
    if (tp_size <= 0 || value % tp_size != 0)
      throw std::invalid_argument("Qwen3.5 TP" + std::to_string(tp_size) + ": " + name +
                                  "=" + std::to_string(value) + " must be divisible by TP");
  };
  divisible(num_attention_heads, "num_attention_heads");
  divisible(linear_num_key_heads, "linear_num_key_heads");
  divisible(linear_num_value_heads, "linear_num_value_heads");
  divisible(intermediate_size, "intermediate_size");
  if (num_key_value_heads >= tp_size) divisible(num_key_value_heads, "num_key_value_heads");
  else if (tp_size % num_key_value_heads != 0)
    throw std::invalid_argument("Qwen3.5 TP must be a multiple of num_key_value_heads for KV replication");
}

Qwen3_5TextConfig Qwen3_5TextConfig::rank_config(std::int64_t tp_size) const {
  validate_tensor_parallel_size(tp_size);
  auto local = *this;
  local.num_attention_heads /= tp_size;
  local.num_key_value_heads = std::max<std::int64_t>(1, num_key_value_heads / tp_size);
  local.linear_num_key_heads /= tp_size;
  local.linear_num_value_heads /= tp_size;
  local.intermediate_size /= tp_size;
  return local;
}

}  // namespace qvac_grid
