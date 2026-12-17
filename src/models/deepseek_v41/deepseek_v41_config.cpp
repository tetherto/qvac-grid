#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"

#include <utility>

namespace qvac_grid {
json::Value normalize_deepseek_v41_config(const json::Value& config) {
  auto values = config.object();
  const auto text = values.extract("text_config");
  const auto vision = values.extract("vision_config");
  if (!text.empty() && !text.mapped().is_null()) {
    auto merged = text.mapped().object();
    merged.erase("model_type");
    for (const auto& [key, value] : values) merged.insert_or_assign(key, value);
    values = std::move(merged);
  }
  if (!vision.empty() && !vision.mapped().is_null()) {
    static constexpr std::pair<const char*, const char*> fields[]{
        {"num_hidden_layers", "vision_n_layers"}, {"hidden_size", "vision_dim"},
        {"num_attention_heads", "vision_n_heads"},
        {"intermediate_size", "vision_inter_dim"},
        {"patch_size", "vision_patch_size"}, {"rope_theta", "vision_rope_theta"},
        {"downsample_ratio", "vision_downsample_ratio"},
        {"max_image_tokens", "vision_max_n_token"},
        {"min_pixels", "vision_min_pixels"}, {"max_wh_ratio", "vision_max_wh_ratio"}};
    const auto& source = vision.mapped().object();
    for (const auto& [from, to] : fields)
      if (const auto it = source.find(from); it != source.end())
        values.try_emplace(to, it->second);
  }
  if (values.contains("model_type"))
    values["model_type"] = json::Value(std::string("deepseek_v41"));
  const auto it = values.find("architectures");
  if (it != values.end() && it->second.is_array()) {
    const auto& a = it->second.array();
    if (a.size() == 1 && a[0].is_string() &&
        a[0].string() == "DeepseekV41ForCausalLM")
      it->second = json::Value(json::Value::Array{
          json::Value(std::string("DeepseekV4ForCausalLM"))});
  }
  return json::Value(std::move(values));
}

json::Value deepseek_v41_config_defaults(const json::Value& normalized) {
  auto values = normalized.object();
  values["model_type"] = json::Value(std::string("deepseek_v41"));
  for (const auto* key : {"vision_n_layers", "candidate_topk_blocks",
                        "candidate_block_size", "engram_vocab_size",
                        "engram_n_heads", "engram_head_dim",
                        "engram_compressed_vocab_size"})
    values.try_emplace(key, json::Value(std::int64_t{0}));
  values.try_emplace("candidate_source_layer_id", json::Value(std::int64_t{-1}));
  values.try_emplace("engram_max_ngram_size", json::Value(std::int64_t{1}));
  values.try_emplace("engram_pad_token_id", json::Value(std::int64_t{2}));
  values.try_emplace("hc_pre_from_prev_sublayer", json::Value(true));
  values.try_emplace("q_head_norm", json::Value(false));
  for (const auto* key : {"kv_source_layer_ids", "index_source_layer_ids",
                        "engram_layer_ids", "engram_num_embeddings"})
    values.try_emplace(key, json::Value(json::Value::Array{}));
  return json::Value(std::move(values));
}
bool deepseek_v41_language_model_only(const json::Value& config, bool flag) {
  return flag || (config.object().contains("language_model_only") &&
                  config.at("language_model_only").boolean());
}

}  // namespace qvac_grid
