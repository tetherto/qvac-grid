#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_config.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace qvac_grid {
namespace {
using Object = json::Value::Object;

const json::Value* present(const Object& c, std::string_view name) {
  const auto i = c.find(std::string(name));
  return i == c.end() || i->second.is_null() ? nullptr : &i->second;
}
std::int64_t required_int(const Object& c, std::string_view name) {
  const auto* v = present(c, name);
  if (!v) throw std::invalid_argument("GlmMoeDsaForCausalLM config requires " + std::string(name));
  return v->integer();
}
std::int64_t int_or(const Object& c, std::string_view name, std::int64_t fallback) {
  const auto* v = present(c, name);
  return v ? v->integer() : fallback;
}
double number_or(const Object& c, std::string_view name, double fallback) {
  const auto* v = present(c, name);
  return v ? v->number() : fallback;
}
bool bool_or(const Object& c, std::string_view name, bool fallback) {
  const auto* v = present(c, name);
  return v ? v->boolean() : fallback;
}
std::string string_or(const Object& c, std::string_view name, std::string fallback) {
  const auto* v = present(c, name);
  return v ? v->string() : fallback;
}
[[noreturn]] void reject(const std::string& what) {
  throw std::invalid_argument("GlmMoeDsaForCausalLM: " + what);
}
}  // namespace

GlmMoeDsaConfig GlmMoeDsaConfig::from_json(std::string_view contents) {
  return from_value(json::parse(contents));
}

GlmMoeDsaConfig GlmMoeDsaConfig::from_model_directory(const std::filesystem::path& directory) {
  std::ifstream input(directory / "config.json");
  if (!input) reject("cannot open " + (directory / "config.json").string());
  std::ostringstream text;
  text << input.rdbuf();
  return from_json(text.str());
}

GlmMoeDsaConfig GlmMoeDsaConfig::from_value(json::Value value) {
  GlmMoeDsaConfig config;
  config.raw_ = std::move(value);
  const auto& c = config.raw_.object();
  if (const auto* arch = present(c, "architectures")) {
    const auto& names = arch->array();
    if (names.empty() || names.front().string() != "GlmMoeDsaForCausalLM")
      reject("config.json architectures[0] is not GlmMoeDsaForCausalLM");
  }
  config.hidden_size = required_int(c, "hidden_size");
  config.num_hidden_layers = required_int(c, "num_hidden_layers");
  config.vocab_size = required_int(c, "vocab_size");
  config.num_attention_heads = required_int(c, "num_attention_heads");
  config.kv_lora_rank = required_int(c, "kv_lora_rank");
  config.qk_nope_head_dim = required_int(c, "qk_nope_head_dim");
  config.qk_rope_head_dim = required_int(c, "qk_rope_head_dim");
  config.v_head_dim = required_int(c, "v_head_dim");
  config.intermediate_size = required_int(c, "intermediate_size");
  config.moe_intermediate_size = required_int(c, "moe_intermediate_size");
  config.n_routed_experts = required_int(c, "n_routed_experts");
  config.n_shared_experts = int_or(c, "n_shared_experts", 0);
  config.num_experts_per_tok = required_int(c, "num_experts_per_tok");
  config.n_group = int_or(c, "n_group", 1);
  config.topk_group = int_or(c, "topk_group", 1);
  config.first_k_dense_replace = int_or(c, "first_k_dense_replace", 0);
  config.moe_layer_freq = int_or(c, "moe_layer_freq", 1);
  config.max_position_embeddings = required_int(c, "max_position_embeddings");
  config.num_nextn_predict_layers = int_or(c, "num_nextn_predict_layers", 0);
  config.index_n_heads = required_int(c, "index_n_heads");
  config.index_head_dim = required_int(c, "index_head_dim");
  config.index_topk = required_int(c, "index_topk");
  config.rms_norm_eps = number_or(c, "rms_norm_eps", 1e-6);
  config.routed_scaling_factor = number_or(c, "routed_scaling_factor", 1.0);
  config.norm_topk_prob = bool_or(c, "norm_topk_prob", true);
  config.rope_interleave = bool_or(c, "rope_interleave", true);
  config.indexer_rope_interleave = bool_or(c, "indexer_rope_interleave", false);
  config.index_share_for_mtp_iteration = bool_or(c, "index_share_for_mtp_iteration", false);
  const auto* q_lora = present(c, "q_lora_rank");
  if (!q_lora) reject("q_lora_rank null (q_proj without LoRA) is not implemented");
  config.q_lora_rank = q_lora->integer();

  // Transformers v5 rope_parameters, or the legacy top-level fields.
  const json::Value* rope_scaling = present(c, "rope_scaling");
  std::string rope_type = "default";
  if (const auto* parameters = present(c, "rope_parameters")) {
    const auto& p = parameters->object();
    config.rope_theta = number_or(p, "rope_theta", number_or(c, "rope_theta", 10000));
    rope_type = string_or(p, "rope_type", string_or(p, "type", "default"));
  } else {
    config.rope_theta = number_or(c, "rope_theta", 10000);
    if (rope_scaling) {
      const auto& s = rope_scaling->object();
      rope_type = string_or(s, "rope_type", string_or(s, "type", "default"));
    }
  }
  if (rope_type != "default")
    reject("rope type " + rope_type + " (deepseek_yarn scaling) is not implemented");

  if (const auto* eos = present(c, "eos_token_id")) {
    if (eos->is_array()) for (const auto& id : eos->array()) config.eos_token_ids.push_back(id.integer());
    else config.eos_token_ids.push_back(eos->integer());
  }
  if (const auto* quant = present(c, "quantization_config")) config.quantization_ = *quant;
  else reject("an unquantized checkpoint is not implemented (block-FP8 quantization_config required)");
  const auto& q = config.quantization_.object();
  if (string_or(q, "quant_method", "") == "modelopt") {
    // ModelOpt MIXED_PRECISION: every quantized module is either a routed
    // expert block in group-16 NVFP4 or a dense MLP projection in FP8.
    if (string_or(q, "quant_algo", "") != "MIXED_PRECISION")
      reject("ModelOpt quant_algo " + string_or(q, "quant_algo", "<none>") +
             " is not implemented (MIXED_PRECISION with NVFP4 experts only)");
    const auto* layers = present(q, "quantized_layers");
    if (!layers || !layers->is_object() || layers->object().empty())
      reject("ModelOpt MIXED_PRECISION needs a quantized_layers map");
    bool experts = false;
    for (const auto& [name, info] : layers->object()) {
      const auto algo = info.is_object() ? string_or(info.object(), "quant_algo", "") : std::string();
      if (name.ends_with(".mlp.experts")) {
        const auto* group = info.is_object() ? present(info.object(), "group_size") : nullptr;
        if (algo != "NVFP4" || (group && group->integer() != 16))
          reject("ModelOpt routed experts must be group-16 NVFP4: " + name);
        experts = true;
      } else if (algo != "FP8") {
        reject("ModelOpt " + algo + " at " + name + " is not implemented (FP8 dense layers only)");
      }
    }
    if (!experts) reject("ModelOpt MIXED_PRECISION without NVFP4 routed experts is not implemented");
    config.nvfp4_experts = true;
    config.weight_block_size = {128, 128};
  } else {
    if (string_or(q, "quant_method", "") != "fp8")
      reject("quant_method " + string_or(q, "quant_method", "<none>") +
             " is not implemented (fp8 or modelopt only)");
    if (string_or(q, "activation_scheme", "") != "dynamic")
      reject("only dynamic FP8 activation scales are implemented");
    if (string_or(q, "fmt", "e4m3") != "e4m3") reject("only e4m3 FP8 weights are implemented");
    const auto* block = present(q, "weight_block_size");
    if (!block || block->array().size() != 2) reject("block-FP8 weights require weight_block_size [n, k]");
    config.weight_block_size = {block->array()[0].integer(), block->array()[1].integer()};
  }
  config.validate();
  return config;
}

void GlmMoeDsaConfig::validate() const {
  const auto& c = raw_.object();
  const auto positive = [](std::int64_t v, const char* name) {
    if (v <= 0) reject(std::string(name) + " must be positive");
  };
  positive(hidden_size, "hidden_size"); positive(num_hidden_layers, "num_hidden_layers");
  positive(vocab_size, "vocab_size"); positive(num_attention_heads, "num_attention_heads");
  positive(q_lora_rank, "q_lora_rank"); positive(kv_lora_rank, "kv_lora_rank");
  positive(qk_nope_head_dim, "qk_nope_head_dim"); positive(qk_rope_head_dim, "qk_rope_head_dim");
  positive(v_head_dim, "v_head_dim"); positive(intermediate_size, "intermediate_size");
  positive(moe_intermediate_size, "moe_intermediate_size");
  positive(n_routed_experts, "n_routed_experts"); positive(num_experts_per_tok, "num_experts_per_tok");
  positive(index_n_heads, "index_n_heads"); positive(index_head_dim, "index_head_dim");
  positive(index_topk, "index_topk"); positive(max_position_embeddings, "max_position_embeddings");
  positive(moe_layer_freq, "moe_layer_freq");
  if (weight_block_size[0] <= 0 || weight_block_size[1] <= 0) reject("weight_block_size must be positive");
  if (string_or(c, "hidden_act", "silu") != "silu") reject("hidden_act must be silu");
  if (string_or(c, "scoring_func", "softmax") != "sigmoid") reject("only sigmoid routing is implemented");
  if (string_or(c, "topk_method", "") != "noaux_tc") reject("only noaux_tc routing is implemented");
  if (bool_or(c, "attention_bias", false)) reject("attention_bias is not implemented");
  if (bool_or(c, "learnable_sink", false))
    reject("learnable attention sinks need the flashmla_sparse/BF16 contract, which is not implemented");
  if (int_or(c, "index_kpool", 1) != 1)
    reject("pooled DSA (index_kpool > 1) belongs to Glm5NextForConditionalGeneration");
  if (bool_or(c, "tie_word_embeddings", false)) reject("tied embeddings are not implemented");
  if (num_nextn_predict_layers < 0 || num_nextn_predict_layers > 1)
    reject("at most one NEXTN layer is implemented");
  if (n_shared_experts < 0 || n_shared_experts > 1) reject("at most one shared expert is implemented");
  if (num_experts_per_tok > n_routed_experts) reject("num_experts_per_tok exceeds n_routed_experts");
  if (n_group <= 0 || topk_group <= 0 || topk_group > n_group || n_routed_experts % n_group)
    reject("invalid n_group/topk_group for the expert count");
  if (const auto* heads = present(c, "num_key_value_heads"); heads && heads->integer() != num_attention_heads)
    reject("MLA requires num_key_value_heads == num_attention_heads");
  if (const auto* head = present(c, "qk_head_dim"); head && head->integer() != qk_head_dim())
    reject("qk_head_dim differs from qk_nope_head_dim + qk_rope_head_dim");
  if (const auto* router = present(c, "moe_router_dtype"); router && router->string() != "float32")
    reject("moe_router_dtype " + router->string() + " is not implemented (fp32 router logits only)");
  if (bool_or(c, "router_fp32", false)) reject("router_fp32 (FP32 gate weights) is not implemented");
  if (first_k_dense_replace < 0 || first_k_dense_replace > num_hidden_layers)
    reject("first_k_dense_replace is outside the layer range");
  // mlp_layer_types restates the dense/sparse rule above; a checkpoint whose
  // list disagrees describes another graph.
  if (const auto* types = present(c, "mlp_layer_types")) {
    const auto& values = types->array();
    if (static_cast<std::int64_t>(values.size()) != num_hidden_layers)
      reject("mlp_layer_types must list every target layer");
    for (std::int64_t layer = 0; layer < num_hidden_layers; ++layer) {
      const auto& kind = values[layer].string();
      if (kind != "dense" && kind != "sparse") reject("unknown mlp_layer_types entry " + kind);
      if ((kind == "sparse") != is_sparse_layer(layer))
        reject("mlp_layer_types disagrees with first_k_dense_replace/moe_layer_freq at layer " +
               std::to_string(layer));
    }
  }
  if (const auto* types = present(c, "indexer_types")) {
    for (const auto& t : types->array())
      if (t.string() != "full" && t.string() != "shared") reject("indexer_types only supports full and shared");
    if (!types->array().empty() && types->array().front().string() != "full")
      reject("indexer_types must start with a full indexer");
  }
  if (skips_topk(0)) reject("layer 0 cannot reuse a previous layer's top-k");
  // The NEXTN layer and every full layer own an indexer; the checkpoint
  // stores exactly those (validated against the weights by the loader).
  (void)indexer_layer_ids();
}

double GlmMoeDsaConfig::softmax_scale() const {
  return std::pow(static_cast<double>(qk_head_dim()), -0.5);
}

bool GlmMoeDsaConfig::is_sparse_layer(std::int64_t layer) const {
  if (layer == nextn_layer_id()) return true;
  return n_routed_experts > 0 && layer >= first_k_dense_replace && layer % moe_layer_freq == 0;
}

bool GlmMoeDsaConfig::skips_topk(std::int64_t layer) const {
  const auto& c = raw_.object();
  if (const auto* types = present(c, "indexer_types"))
    return layer >= 0 && static_cast<std::size_t>(layer) < types->array().size() &&
           types->array()[layer].string() == "shared";
  const auto factor = int_or(c, "cli_factor", 1);
  if (factor <= 0) reject("cli_factor must be positive");
  if (factor > 1) return layer % factor != 0;
  if (const auto* pattern = present(c, "index_topk_pattern")) {
    if (pattern->is_string())
      return static_cast<std::size_t>(layer) < pattern->string().size() && pattern->string()[layer] == 'S';
    return static_cast<std::size_t>(layer) < pattern->array().size() &&
           pattern->array()[layer].string() == "S";
  }
  const auto freq = int_or(c, "index_topk_freq", 1);
  if (freq <= 0) reject("index_topk_freq must be positive");
  if (const auto* offset = present(c, "index_skip_topk_offset")) {
    if (offset->integer() <= 0) reject("index_skip_topk_offset must be positive");
    return std::max<std::int64_t>(layer - offset->integer() + 1, 0) % freq != 0;
  }
  return std::max<std::int64_t>(layer - 1, 0) % freq != 0;
}

std::vector<std::int64_t> GlmMoeDsaConfig::indexer_layer_ids() const {
  std::vector<std::int64_t> ids;
  for (std::int64_t layer = 0; layer < num_hidden_layers; ++layer)
    if (!skips_topk(layer)) ids.push_back(layer);
  if (num_nextn_predict_layers) ids.push_back(nextn_layer_id());
  return ids;
}

void GlmMoeDsaConfig::validate_tensor_parallel_size(std::int64_t tp) const {
  if (tp <= 0) reject("tensor parallel size must be positive");
  const auto [bn, bk] = weight_block_size;
  const auto divisible = [&](std::int64_t total, std::int64_t block, const std::string& what) {
    if (total % tp) reject(what + " (" + std::to_string(total) + ") is not divisible by --tp-size " +
                           std::to_string(tp));
    if (block && (total / tp) % block)
      reject(what + " per rank (" + std::to_string(total / tp) + ") is not a multiple of the " +
             std::to_string(block) + "-wide FP8 scale block at --tp-size " + std::to_string(tp));
  };
  if (num_attention_heads % tp)
    reject("num_attention_heads (" + std::to_string(num_attention_heads) +
           ") is not divisible by --tp-size " + std::to_string(tp));
  divisible(num_attention_heads * qk_head_dim(), bn, "q_b_proj output");
  divisible(num_attention_heads * (qk_nope_head_dim + v_head_dim), bn, "kv_b_proj output");
  divisible(num_attention_heads * v_head_dim, bk, "o_proj input");
  divisible(intermediate_size, bn, "dense MLP intermediate_size");
  divisible(moe_intermediate_size, bn, "moe_intermediate_size");
  if (n_shared_experts) divisible(moe_intermediate_size * n_shared_experts, bn, "shared expert intermediate");
}

}  // namespace qvac_grid
