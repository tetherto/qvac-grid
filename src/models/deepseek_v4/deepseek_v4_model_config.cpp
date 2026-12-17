#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace qvac_grid {
namespace {

using Object = json::Value::Object;

const json::Value* optional(const Object& object, std::string_view key) {
  const auto found = object.find(key);
  return found == object.end() || found->second.is_null() ? nullptr
                                                          : &found->second;
}

std::int64_t integer(const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr)
    throw std::runtime_error("DeepSeek V4 config is missing field: " +
                             std::string(key));
  return value->integer();
}

double number(const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr)
    throw std::runtime_error("DeepSeek V4 config is missing field: " +
                             std::string(key));
  return value->number();
}

std::string string(const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr)
    throw std::runtime_error("DeepSeek V4 config is missing field: " +
                             std::string(key));
  return value->string();
}

bool boolean(const Object& object, std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr)
    throw std::runtime_error("DeepSeek V4 config is missing field: " +
                             std::string(key));
  return value->boolean();
}

std::vector<std::int64_t> integer_array(const Object& object,
                                        std::string_view key) {
  const auto* value = optional(object, key);
  if (value == nullptr)
    throw std::runtime_error("DeepSeek V4 config is missing field: " +
                             std::string(key));
  std::vector<std::int64_t> result;
  for (const auto& item : value->array()) result.push_back(item.integer());
  return result;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input) throw std::runtime_error("Could not open " + path.string());
  const auto size = input.tellg();
  if (size < 0) throw std::runtime_error("Could not size " + path.string());
  std::string result(static_cast<std::size_t>(size), '\0');
  input.seekg(0);
  if (size != 0 && !input.read(result.data(), size))
    throw std::runtime_error("Could not read " + path.string());
  return result;
}

void require_positive(std::string_view field, std::int64_t value) {
  if (value <= 0)
    throw std::runtime_error("DeepSeek V4 " + std::string(field) +
                             " must be positive");
}

void require_divisible(std::string_view field, std::int64_t value,
                       std::int64_t divisor) {
  if (value % divisor != 0) {
    throw std::runtime_error(
        "DeepSeek V4 TP" + std::to_string(divisor) + " is invalid: " +
        std::string(field) + "=" + std::to_string(value) +
        " is not divisible by tensor_parallel_size=" +
        std::to_string(divisor));
  }
}

}  // namespace

DeepseekV4ModelConfig
DeepseekV4ModelConfig::from_json(std::string_view contents) {
  const auto root_value = json::parse(contents);
  const auto& root = root_value.object();
  DeepseekV4ModelConfig result;
  for (const auto& architecture : root.at("architectures").array())
    result.architectures.push_back(architecture.string());
  result.model_type = string(root, "model_type");
  result.torch_dtype = string(root, "torch_dtype");
  result.hidden_act = string(root, "hidden_act");
  result.expert_dtype = string(root, "expert_dtype");
  result.scoring_func = string(root, "scoring_func");
  result.topk_method = string(root, "topk_method");
  result.vocab_size = integer(root, "vocab_size");
  // config.json eos_token_id: one id or a list (absent: none).
  if (const auto* eos = optional(root, "eos_token_id")) {
    if (eos->is_array()) {
      for (const auto& item : eos->array()) result.eos_token_ids.push_back(item.integer());
    } else {
      result.eos_token_ids.push_back(eos->integer());
    }
  }
  result.hidden_size = integer(root, "hidden_size");
  result.num_hidden_layers = integer(root, "num_hidden_layers");
  result.max_position_embeddings = integer(root, "max_position_embeddings");
  result.num_attention_heads = integer(root, "num_attention_heads");
  result.num_key_value_heads = integer(root, "num_key_value_heads");
  result.head_dim = integer(root, "head_dim");
  result.q_lora_rank = integer(root, "q_lora_rank");
  result.o_lora_rank = integer(root, "o_lora_rank");
  result.qk_rope_head_dim = integer(root, "qk_rope_head_dim");
  result.o_groups = integer(root, "o_groups");
  result.index_n_heads = integer(root, "index_n_heads");
  result.index_head_dim = integer(root, "index_head_dim");
  result.index_topk = integer(root, "index_topk");
  result.n_routed_experts = integer(root, "n_routed_experts");
  result.n_shared_experts = integer(root, "n_shared_experts");
  result.num_experts_per_tok = integer(root, "num_experts_per_tok");
  result.n_group = optional(root, "n_group")
                       ? integer(root, "n_group")
                       : 1;
  result.topk_group = optional(root, "topk_group")
                          ? integer(root, "topk_group")
                          : 1;
  result.moe_intermediate_size = integer(root, "moe_intermediate_size");
  result.num_hash_layers = integer(root, "num_hash_layers");
  result.sliding_window = integer(root, "sliding_window");
  result.hc_mult = integer(root, "hc_mult");
  result.hc_sinkhorn_iters = integer(root, "hc_sinkhorn_iters");
  result.num_nextn_predict_layers = integer(root, "num_nextn_predict_layers");
  result.dspark_block_size = integer(root, "dspark_block_size");
  result.dspark_noise_token_id = integer(root, "dspark_noise_token_id");
  result.dspark_markov_rank = integer(root, "dspark_markov_rank");
  result.dspark_target_layer_ids =
      integer_array(root, "dspark_target_layer_ids");
  if (optional(root, "sample_from_anchor"))
    result.dspark_sample_from_anchor = boolean(root, "sample_from_anchor");
  if (optional(root, "dspark_markov_head_type"))
    result.dspark_markov_head_type = string(root, "dspark_markov_head_type");
  else if (optional(root, "markov_head_type"))
    result.dspark_markov_head_type = string(root, "markov_head_type");
  std::transform(result.dspark_markov_head_type.begin(),
                 result.dspark_markov_head_type.end(),
                 result.dspark_markov_head_type.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  result.compress_ratios = integer_array(root, "compress_ratios");
  result.rms_norm_eps = number(root, "rms_norm_eps");
  result.hc_eps = number(root, "hc_eps");
  result.rope_theta = number(root, "rope_theta");
  result.compress_rope_theta = number(root, "compress_rope_theta");
  // rope_scaling may be absent: factor/beta_fast/beta_slow default to
  // 1.0/32/1, and compressed layers read
  // scaling["original_max_position_embeddings"] for YaRN.
  if (const auto* scaling_value = optional(root, "rope_scaling");
      scaling_value != nullptr && !scaling_value->is_null()) {
    result.rope_scaling = *scaling_value;
    const auto& scaling = scaling_value->object();
    if (optional(scaling, "type")) result.rope_scaling_type = string(scaling, "type");
    if (optional(scaling, "factor"))
      result.rope_scaling_factor = number(scaling, "factor");
    if (optional(scaling, "beta_fast"))
      result.rope_scaling_beta_fast = number(scaling, "beta_fast");
    if (optional(scaling, "beta_slow"))
      result.rope_scaling_beta_slow = number(scaling, "beta_slow");
    if (optional(scaling, "original_max_position_embeddings"))
      result.rope_scaling_original_max_position_embeddings =
          integer(scaling, "original_max_position_embeddings");
  }
  if (optional(root, "first_k_dense_replace"))
    result.first_k_dense_replace = integer(root, "first_k_dense_replace");
  if (optional(root, "moe_layer_freq"))
    result.moe_layer_freq = integer(root, "moe_layer_freq");
  if (optional(root, "router_fp32"))
    result.router_fp32 = boolean(root, "router_fp32");
  if (optional(root, "enable_lm_head_fp32"))
    result.enable_lm_head_fp32 = boolean(root, "enable_lm_head_fp32");
  result.routed_scaling_factor = number(root, "routed_scaling_factor");
  result.swiglu_limit = number(root, "swiglu_limit");
  result.attention_bias = boolean(root, "attention_bias");
  result.tie_word_embeddings = boolean(root, "tie_word_embeddings");
  result.norm_topk_prob = boolean(root, "norm_topk_prob");
  if (optional(root, "unified_kv"))
    result.unified_kv = boolean(root, "unified_kv");
  const auto& quantization = root.at("quantization_config").object();
  result.quant_method = string(quantization, "quant_method");
  result.quant_format = string(quantization, "fmt");
  result.quant_scale_format = string(quantization, "scale_fmt");
  result.weight_block_size = integer_array(quantization, "weight_block_size");
  result.validate();
  return result;
}

DeepseekV4ModelConfig DeepseekV4ModelConfig::from_model_directory(
    const std::filesystem::path& model_directory) {
  return from_json(read_file(model_directory / "config.json"));
}

void DeepseekV4ModelConfig::validate() const {
  if (model_type != "deepseek_v4" || architectures.empty() ||
      architectures.front() != "DeepseekV4ForCausalLM") {
    throw std::runtime_error("Checkpoint is not DeepseekV4ForCausalLM");
  }
  for (const auto [field, value] :
       {std::pair{"vocab_size", vocab_size},
        std::pair{"hidden_size", hidden_size},
        std::pair{"num_hidden_layers", num_hidden_layers},
        std::pair{"num_attention_heads", num_attention_heads},
        std::pair{"head_dim", head_dim},
        std::pair{"hc_mult", hc_mult},
        std::pair{"hc_sinkhorn_iters", hc_sinkhorn_iters},
        std::pair{"num_experts_per_tok", num_experts_per_tok},
        std::pair{"n_group", n_group},
        std::pair{"topk_group", topk_group},
        std::pair{"n_routed_experts", n_routed_experts},
        std::pair{"moe_intermediate_size", moe_intermediate_size}}) {
    require_positive(field, value);
  }
  if (!(routed_scaling_factor > 0.0) || !(swiglu_limit > 0.0))
    throw std::runtime_error("DeepSeek V4 MoE scaling/clamp is invalid");
  if (compress_ratios.size() !=
      static_cast<std::size_t>(num_hidden_layers + num_hash_layers)) {
    throw std::runtime_error(
        "DeepSeek V4 compress_ratios does not cover target and hash layers");
  }
  if (dspark_target_layer_ids.empty() || dspark_block_size <= 0 ||
      dspark_markov_rank <= 0) {
    throw std::runtime_error("DeepSeek V4 bundled DSpark config is incomplete");
  }
  // The Markov head and its packaged kernels implement the vanilla form only
  // (not "gated" or "rnn").
  if (dspark_markov_head_type != "vanilla")
    throw std::runtime_error(
        "DeepSeek V4 DSpark markov_head_type must be \"vanilla\", got \"" +
        dspark_markov_head_type + "\"");
  if (weight_block_size != std::vector<std::int64_t>({128, 128}))
    throw std::runtime_error("DeepSeek V4 requires FP8 128x128 weight blocks");
  if (torch_dtype != "bfloat16" || hidden_act != "silu" ||
      expert_dtype != "fp4" || quant_method != "fp8" ||
      quant_format != "e4m3" || quant_scale_format != "ue8m0") {
    throw std::runtime_error(
        "DeepSeek V4 checkpoint dtype/quantization is unsupported");
  }
  if (attention_bias || tie_word_embeddings || !norm_topk_prob)
    throw std::runtime_error("DeepSeek V4 boolean model invariants mismatch");
  // These select dense MLP layers, MoE layer cadence, fp32 router logits and
  // an fp32 lm_head. The packaged kernels only implement the DeepSeek V4
  // defaults, so refuse a checkpoint that needs otherwise.
  if (first_k_dense_replace != 0)
    throw std::runtime_error(
        "DeepSeek V4 first_k_dense_replace != 0 (dense MLP layers) is not "
        "supported natively");
  if (moe_layer_freq != 1)
    throw std::runtime_error(
        "DeepSeek V4 moe_layer_freq != 1 is not supported natively");
  if (router_fp32)
    throw std::runtime_error(
        "DeepSeek V4 router_fp32=true is not supported natively");
  if (enable_lm_head_fp32)
    throw std::runtime_error(
        "DeepSeek V4 enable_lm_head_fp32=true is not supported natively");
  if (!rope_scaling_type.empty() && rope_scaling_type != "yarn")
    throw std::runtime_error(
        "DeepSeek V4 rope_scaling.type must be \"yarn\", got \"" +
        rope_scaling_type + "\"");
}

void DeepseekV4ModelConfig::validate_tensor_parallel(
    std::int64_t tensor_parallel_size) const {
  if (tensor_parallel_size <= 0)
    throw std::runtime_error("tensor_parallel_size must be positive");
  // These are all rank-local partitions. Reporting the first failing
  // dimension makes invalid TP choices actionable.
  require_divisible("hidden_size", hidden_size, tensor_parallel_size);
  require_divisible("vocab_size", vocab_size, tensor_parallel_size);
  require_divisible("num_attention_heads", num_attention_heads,
                    tensor_parallel_size);
  require_divisible("index_n_heads", index_n_heads, tensor_parallel_size);
  require_divisible("q_lora_rank", q_lora_rank, tensor_parallel_size);
  require_divisible("o_lora_rank", o_lora_rank, tensor_parallel_size);
  require_divisible("o_groups", o_groups, tensor_parallel_size);
  require_divisible("n_routed_experts", n_routed_experts,
                    tensor_parallel_size);
  require_divisible("moe_intermediate_size", moe_intermediate_size,
                    tensor_parallel_size);
  for (const auto block : weight_block_size) {
    require_divisible("hidden_size/quantization_group", hidden_size, block);
    require_divisible("moe_intermediate_size/quantization_group",
                      moe_intermediate_size, block);
  }
}

void DeepseekV4ModelConfig::validate_runtime_compatibility(
    std::int64_t tensor_parallel_size, std::int64_t max_sequence_length,
    std::int64_t layer_limit) const {
  validate();
  validate_tensor_parallel(tensor_parallel_size);
  if (max_sequence_length <= 0 ||
      max_sequence_length > max_position_embeddings) {
    throw std::runtime_error("DeepSeek V4 sequence capacity is invalid");
  }
  if (layer_limit < 0 || layer_limit > num_hidden_layers)
    throw std::runtime_error("DeepSeek V4 layer limit is invalid");
}

}  // namespace qvac_grid
