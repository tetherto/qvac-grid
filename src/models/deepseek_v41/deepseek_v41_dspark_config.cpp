#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_config.h"
#include <charconv>
#include <set>

namespace qvac_grid {
DeepseekV41DSparkConfig DeepseekV41DSparkConfig::from_config(const json::Value& raw) {
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  DeepseekV41DSparkConfig out;
  out.gamma=c.at("dspark_block_size").integer();
  out.noise_token=c.at("dspark_noise_token_id").integer();
  out.markov_rank=c.at("dspark_markov_rank").integer();
  if(c.object().contains("sample_from_anchor"))out.sample_from_anchor=c.at("sample_from_anchor").boolean();
  std::set<std::int64_t> seen;
  for(const auto& value:c.at("dspark_target_layer_ids").array()) {
    const auto layer=value.integer();
    if(layer<0 || layer>=c.at("num_hidden_layers").integer() || !seen.insert(layer).second)
      throw std::invalid_argument("DSpark target hidden layers must be distinct target layer ids");
    out.target_layers.push_back(layer);
  }
  if(out.gamma<=0 || out.markov_rank<=0 || out.target_layers.empty() ||
     out.noise_token<0 || out.noise_token>=c.at("vocab_size").integer() ||
     static_cast<std::int64_t>(out.target_layers.size())!=c.at("num_nextn_predict_layers").integer())
    throw std::invalid_argument("invalid V4.1 DSpark block/stage/Markov configuration");
  return out;
}
json::Value DeepseekV41DSparkConfig::stage_config(const json::Value& raw) const {
  auto object=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw)).object();
  object["num_hidden_layers"]=json::Value(static_cast<std::int64_t>(target_layers.size()));
  object["n_routed_experts"]=object.at("dspark_n_routed_experts");
  object["num_experts_per_tok"]=object.at("dspark_num_experts_per_tok");
  if(object.at("n_routed_experts").integer()<=0 || object.at("num_experts_per_tok").integer()<=0 ||
     object.at("num_experts_per_tok").integer()>object.at("n_routed_experts").integer())
    throw std::invalid_argument("invalid DSpark draft expert configuration");
  for(const auto* key:{"kv_source_layer_ids","index_source_layer_ids","engram_layer_ids","engram_num_embeddings"})
    object[key]=json::Value(json::Value::Array{});
  object["compress_ratios"]=json::Value(json::Value::Array(target_layers.size(),json::Value(std::int64_t{0})));
  object["vision_n_layers"]=json::Value(std::int64_t{0});
  object["candidate_source_layer_id"]=json::Value(std::int64_t{-1});
  return json::Value(std::move(object));
}
std::string deepseek_v41_dspark_parameter_name(std::string_view name) {
  if(!name.starts_with("mtp."))return {};
  const auto dot=name.find('.',4);
  if(dot==std::string_view::npos)return {};
  std::int64_t stage=-1;
  const auto [end,error]=std::from_chars(name.data()+4,name.data()+dot,stage);
  if(error!=std::errc{} || end!=name.data()+dot || stage<0)
    throw std::invalid_argument("invalid DSpark checkpoint stage id");
  const auto rest=name.substr(dot+1);
  if(rest.starts_with("markov_head.embed."))return "markov_head.markov_w1."+std::string(rest.substr(18));
  if(rest.starts_with("markov_head.head."))return "markov_head.markov_w2."+std::string(rest.substr(17));
  if(rest.starts_with("confidence_head."))return std::string(rest);
  auto mapped="layers."+std::to_string(stage)+"."+std::string(rest);
  if(mapped.ends_with(".main_proj.scale"))mapped=mapped.substr(0,mapped.size()-6)+".weight_scale_inv";
  return mapped;
}
}  // namespace qvac_grid
