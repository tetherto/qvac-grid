#include "qvac_grid/models/glm5_next/glm5_next_config.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>

namespace qvac_grid {
namespace {
using V = json::Value;
const V* find(const V::Object& o, std::string_view key) {
  const auto i = o.find(key);
  return i == o.end() ? nullptr : &i->second;
}
bool present(const V::Object& o, std::string_view key) {
  const auto* p = find(o, key);
  return p && !p->is_null();
}
// Constructor defaults, not checkpoint geometry. Optional index/pool fields
// passed in **kwargs deliberately have no invented default here.
V::Object defaults() {
  return json::parse(R"({
    "model_type":"glm5_next_text", "vocab_size":154880,
    "hidden_size":4096, "head_dim":null, "intermediate_size":12288,
    "moe_intermediate_size":2048, "num_hidden_layers":45,
    "num_attention_heads":64, "num_key_value_heads":null,
    "hidden_act":"silu", "max_position_embeddings":1013760,
    "rms_norm_eps":0.00001, "use_cache":true, "pad_token_id":null,
    "bos_token_id":null, "eos_token_id":null, "rope_theta":800000.0,
    "rope_scaling":null, "partial_rotary_factor":1.0,
    "tie_word_embeddings":false, "attention_bias":false,
    "attention_dropout":0.0, "n_routed_experts":288,
    "num_experts_per_tok":8, "n_shared_experts":1, "n_group":1,
    "topk_group":1, "norm_topk_prob":true, "routed_scaling_factor":2.5,
    "scoring_func":"sigmoid", "topk_method":"noaux_tc",
    "first_k_dense_replace":3, "moe_layer_freq":1, "q_lora_rank":1536,
    "kv_lora_rank":512, "qk_nope_head_dim":256, "qk_rope_head_dim":0,
    "v_head_dim":256, "swiglu_limit":null, "mhc":false, "hc_mult":4,
    "hc_sinkhorn_iters":20, "hc_eps":0.000001,
    "num_nextn_predict_layers":1, "linear_head_dim":128,
    "linear_num_heads":64, "linear_conv_kernel_dim":4,
    "linear_lower_bound":null, "gate_lower_bound":null,
    "linear_attn_config":null, "index_head_dim":null, "index_topk":null,
    "index_n_heads":null, "index_topk_freq":1,
    "index_topk_pattern":null, "index_skip_topk_offset":null
  })").object();
}
}  // namespace

Glm5NextConfig Glm5NextConfig::from_json(std::string_view contents) {
  const auto root = json::parse(contents).object();
  auto text = defaults();
  // _GLM5_NEXT_TOP_LEVEL_CONFIG_KEYS: only these root values participate in
  // text resolution. Nested text values always win, including explicit null.
  for (const auto& [key, value] : root)
    if (text.contains(key) || key == "architectures" || key == "quantization_config" ||
        key == "rope_parameters" || key == "index_kpool" ||
        key == "index_kpool_always_select_tail" || key == "index_kpool_compress" ||
        key == "index_share_for_mtp_iteration" || key == "indexer_rope_interleave" ||
        key == "layer_types" || key == "mlp_layer_types")
      if (key != "model_type") text[key] = value;
  if (present(root, "text_config"))
    for (const auto& [key, value] : root.at("text_config").object()) text[key] = value;
  if (!present(text, "rope_scaling") && present(text, "rope_parameters"))
    text["rope_scaling"] = text.at("rope_parameters");
  if (present(text, "rope_parameters")) {
    const auto& rope = text.at("rope_parameters").object();
    for (const auto* key : {"rope_theta", "partial_rotary_factor"})
      if (const auto* value = find(rope, key)) text[key] = *value;
  }
  if (!present(text, "gate_lower_bound")) text["gate_lower_bound"] = text.at("linear_lower_bound");
  if (!present(text, "linear_attn_config")) {
    V::Array kda, full;
    const auto* types = present(text, "layer_types") ? find(text, "layer_types") : nullptr;
    for (std::int64_t l = 0; l < text.at("num_hidden_layers").integer(); ++l) {
      const bool linear = types ? (static_cast<std::size_t>(l) < types->array().size() &&
          types->array()[l].string() == "linear_attention") : l % 4 != 3;
      (linear ? kda : full).emplace_back(l);
    }
    text["linear_attn_config"] = V(V::Object{
        {"full_attn_layers", V(std::move(full))}, {"kda_layers", V(std::move(kda))},
        {"head_dim", text.at("linear_head_dim")}, {"num_heads", text.at("linear_num_heads")},
        {"short_conv_kernel_size", text.at("linear_conv_kernel_dim")},
        {"gate_lower_bound", text.at("gate_lower_bound")}});
  }
  Glm5NextConfig result;
  result.vision_ = find(root, "vision_config") ? root.at("vision_config") : V();
  result.quantization_ = present(text, "quantization_config") ? text.at("quantization_config") :
      (find(root, "quantization_config") ? root.at("quantization_config") : V());
  result.text_ = V(std::move(text));
  result.validate();
  return result;
}

Glm5NextConfig Glm5NextConfig::from_model_directory(const std::filesystem::path& path) {
  std::ifstream input(path / "config.json");
  if (!input) throw std::runtime_error("Could not open " + (path / "config.json").string());
  return from_json(std::string(std::istreambuf_iterator<char>(input), {}));
}
bool Glm5NextConfig::is_kda_layer(std::int64_t layer) const {
  if (layer < 0 || layer >= integer("num_hidden_layers")) throw std::out_of_range("GLM layer index");
  for (const auto& id : text_.object().at("linear_attn_config").object().at("kda_layers").array())
    if (id.integer() == layer) return true;
  return false;
}
bool Glm5NextConfig::is_sparse_layer(std::int64_t layer) const {
  // Sparse layers are decided by these fields, not mlp_layer_types.
  const auto& experts = text_.object().at("n_routed_experts");
  return !experts.is_null() && layer >= integer("first_k_dense_replace") &&
      layer % integer("moe_layer_freq") == 0;
}
std::vector<std::int64_t> Glm5NextConfig::linear_layer_ids() const {
  std::vector<std::int64_t> ids;
  for (std::int64_t i = 0; i < integer("num_hidden_layers"); ++i) if (is_kda_layer(i)) ids.push_back(i);
  return ids;
}
std::vector<std::int64_t> Glm5NextConfig::full_attention_layer_ids() const {
  std::vector<std::int64_t> ids;
  for (std::int64_t i = 0; i < integer("num_hidden_layers"); ++i) if (!is_kda_layer(i)) ids.push_back(i);
  return ids;
}
void Glm5NextConfig::validate() const {
  for (const auto* key : {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
                         "intermediate_size", "moe_intermediate_size", "moe_layer_freq"})
    if (integer(key) <= 0) throw std::invalid_argument(std::string("GLM invalid ") + key);
  const auto& linear = text_.object().at("linear_attn_config").object();
  for (const auto* key : {"head_dim", "num_heads", "short_conv_kernel_size"})
    if (linear.at(key).integer() <= 0) throw std::invalid_argument(std::string("GLM invalid KDA ") + key);
  std::set<std::int64_t> seen;
  for (const auto& id : linear.at("kda_layers").array())
    if (id.integer() < 0 || id.integer() >= integer("num_hidden_layers") || !seen.insert(id.integer()).second)
      throw std::invalid_argument("GLM invalid/duplicate KDA layer index");
}
void Glm5NextConfig::validate_tensor_parallel_size(std::int64_t tp) const {
  if (tp <= 0) throw std::invalid_argument("GLM TP size must be positive");
  for (const auto* key : {"num_attention_heads", "intermediate_size", "moe_intermediate_size"})
    if (integer(key) % tp) throw std::invalid_argument(std::string("GLM TP does not divide ") + key);
  if (text_.object().at("linear_attn_config").object().at("num_heads").integer() % tp)
    throw std::invalid_argument("GLM TP does not divide KDA heads");
}
}  // namespace qvac_grid
