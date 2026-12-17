#include "qvac_grid/models/deepseek_v4/deepseek_v4_weight_schema.h"

#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <fstream>
#include <optional>
#include <stdexcept>

namespace qvac_grid {
namespace {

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

void require_tensor(const std::unordered_set<std::string>& tensors,
                    const std::string& name) {
  if (!tensors.contains(name))
    throw std::runtime_error("DeepSeek V4 checkpoint is missing tensor: " +
                             name);
}

bool starts_with(std::string_view value, std::string_view prefix) {
  return value.starts_with(prefix);
}

void replace_all(std::string& value, std::string_view before,
                 std::string_view after) {
  std::size_t position = 0;
  while ((position = value.find(before, position)) != std::string::npos) {
    value.replace(position, before.size(), after);
    position += after.size();
  }
}

}  // namespace

DeepseekV4WeightSchema
DeepseekV4WeightSchema::from_index_json(std::string_view contents) {
  const auto root = json::parse(contents).object();
  const auto& weight_map = root.at("weight_map").object();
  if (weight_map.empty())
    throw std::runtime_error("DeepSeek V4 safetensors weight_map is empty");
  DeepseekV4WeightSchema result;
  result.tensor_names_.reserve(weight_map.size());
  for (const auto& [tensor, shard_value] : weight_map) {
    const std::string& shard = shard_value.string();
    const std::filesystem::path shard_path(shard);
    if (tensor.empty() || shard.empty() || shard_path.has_parent_path() ||
        shard_path.extension() != ".safetensors" ||
        !result.tensor_names_.insert(tensor).second) {
      throw std::runtime_error(
          "Invalid DeepSeek V4 safetensors index record");
    }
    result.shard_files_.insert(shard);
    result.weight_map_.emplace(tensor, shard);
  }
  return result;
}

DeepseekV4WeightSchema DeepseekV4WeightSchema::from_model_directory(
    const std::filesystem::path& model_directory) {
  return from_index_json(
      read_file(model_directory / "model.safetensors.index.json"));
}

void DeepseekV4WeightSchema::validate(
    const DeepseekV4ModelConfig& config,
    const std::filesystem::path& model_directory) const {
  for (const auto& shard : shard_files_) {
    const auto path = model_directory / shard;
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error) || error)
      throw std::runtime_error("DeepSeek V4 shard is absent: " + path.string());
  }
  for (const std::string& root :
       {"embed.weight", "hc_head_base", "hc_head_fn", "hc_head_scale",
        "norm.weight", "head.weight"}) {
    require_tensor(tensor_names_, root);
  }

  const auto validate_decoder = [&](const std::string& prefix,
                                    bool hash_routing_layer) {
    for (const std::string& suffix :
         {"hc_attn_base", "hc_ffn_base", "hc_attn_fn", "hc_attn_scale",
          "hc_ffn_fn", "hc_ffn_scale", "attn.wq_a.weight",
          "attn.wq_a.scale", "attn.wq_b.weight", "attn.wq_b.scale",
          "attn.q_norm.weight", "attn.wo_a.weight", "attn.wo_a.scale",
          "attn.wkv.weight", "attn.wkv.scale", "attn.kv_norm.weight",
          "attn.wo_b.weight", "attn.wo_b.scale", "attn_norm.weight",
          "ffn_norm.weight", "ffn.shared_experts.w1.weight",
          "ffn.shared_experts.w1.scale", "ffn.shared_experts.w2.weight",
          "ffn.shared_experts.w2.scale", "ffn.shared_experts.w3.weight",
          "ffn.shared_experts.w3.scale", "ffn.gate.weight"}) {
      require_tensor(tensor_names_, prefix + suffix);
    }
    require_tensor(tensor_names_,
                   prefix + "ffn.gate." +
                       (hash_routing_layer ? "tid2eid" : "bias"));
    for (std::int64_t expert = 0; expert < config.n_routed_experts;
         ++expert) {
      const std::string expert_prefix =
          prefix + "ffn.experts." + std::to_string(expert) + ".";
      for (const std::string& suffix :
           {"w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight",
            "w3.scale"}) {
        require_tensor(tensor_names_, expert_prefix + suffix);
      }
    }
  };

  for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer) {
    validate_decoder("layers." + std::to_string(layer) + ".",
                     layer < config.num_hash_layers);
  }

  const auto dspark_stages = config.dspark_target_layer_ids.size();
  for (std::size_t stage = 0; stage < dspark_stages; ++stage) {
    const std::string prefix = "mtp." + std::to_string(stage) + ".";
    validate_decoder(prefix, false);
  }
  require_tensor(tensor_names_, "mtp.0.main_norm.weight");
  const std::string final_prefix =
      "mtp." + std::to_string(dspark_stages - 1) + ".";
  require_tensor(tensor_names_, final_prefix + "norm.weight");
  require_tensor(tensor_names_,
                 final_prefix + "markov_head.markov_w1.weight");
  require_tensor(tensor_names_,
                 final_prefix + "markov_head.markov_w2.weight");
  require_tensor(tensor_names_,
                 final_prefix + "confidence_head.proj.weight");
}

std::string DeepseekV4WeightSchema::remap_target_weight_name(
    std::string_view checkpoint_name) {
  std::string name(checkpoint_name);
  if (starts_with(name, "embed."))
    return "model.embed_tokens." + name.substr(6);
  if (starts_with(name, "head."))
    return "lm_head." + name.substr(5);
  if (name == "norm.weight")
    return "model.norm.weight";
  if (starts_with(name, "hc_head_"))
    return "model." + name;
  if (starts_with(name, "layers."))
    name = "model." + name;
  replace_all(name, ".attn.", ".self_attn.");
  replace_all(name, ".ffn.", ".mlp.");
  replace_all(name, ".attn_norm.", ".input_layernorm.");
  replace_all(name, ".ffn_norm.", ".post_attention_layernorm.");
  if (name.find("self_attn") != std::string::npos &&
      name.ends_with(".scale")) {
    name.erase(name.size() - 6);
    name += ".weight_scale_inv";
  }
  replace_all(name, ".gate.tid2eid", ".topk.tid2eid");
  replace_all(name, ".gate.bias", ".gate.e_score_correction_bias");
  replace_all(name, ".w1.", ".gate_proj.");
  replace_all(name, ".w2.", ".down_proj.");
  replace_all(name, ".w3.", ".up_proj.");
  if (name.find("mlp") != std::string::npos && name.ends_with(".scale")) {
    name.erase(name.size() - 6);
    name += ".weight_scale_inv";
  }
  return name;
}

std::optional<std::string> DeepseekV4WeightSchema::remap_dspark_weight_name(
    std::string_view checkpoint_name, bool confidence_head_enabled) {
  if (starts_with(checkpoint_name, "embed.") ||
      starts_with(checkpoint_name, "embed_tokens.") ||
      starts_with(checkpoint_name, "head.") ||
      starts_with(checkpoint_name, "lm_head.") ||
      checkpoint_name.find("rotary_emb.inv_freq") != std::string_view::npos ||
      !starts_with(checkpoint_name, "mtp.")) {
    return std::nullopt;
  }
  const std::size_t stage_end = checkpoint_name.find('.', 4);
  if (stage_end == std::string_view::npos)
    return std::nullopt;
  const std::string stage(checkpoint_name.substr(4, stage_end - 4));
  if (stage.empty() ||
      !std::all_of(stage.begin(), stage.end(),
                   [](unsigned char value) { return value >= '0' && value <= '9'; }))
    return std::nullopt;
  std::string rest(checkpoint_name.substr(stage_end + 1));
  if (starts_with(rest, "markov_head."))
    return "markov_head." + rest.substr(12);
  if (starts_with(rest, "confidence_head.")) {
    if (!confidence_head_enabled)
      return std::nullopt;
    return "confidence_head." + rest.substr(16);
  }
  replace_all(rest, "attn.", "self_attn.");
  replace_all(rest, "ffn.", "mlp.");
  replace_all(rest, "attn_norm.", "input_layernorm.");
  replace_all(rest, "ffn_norm.", "post_attention_layernorm.");
  replace_all(rest, ".w1.", ".gate_proj.");
  replace_all(rest, ".w2.", ".down_proj.");
  replace_all(rest, ".w3.", ".up_proj.");
  replace_all(rest, ".gate.tid2eid", ".topk.tid2eid");
  replace_all(rest, ".gate.bias", ".gate.e_score_correction_bias");
  replace_all(rest, ".scale", ".weight_scale_inv");
  return "stages." + stage + "." + rest;
}

}  // namespace qvac_grid
