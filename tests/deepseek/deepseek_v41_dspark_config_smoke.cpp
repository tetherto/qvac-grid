#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_config.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_parameters.h"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main() {
  try {
    std::ifstream file("tests/deepseek/fixtures/deepseek_v41_flash_config.json");
    std::ostringstream text;text<<file.rdbuf();auto raw=json::parse(text.str());
    const auto draft=DeepseekV41DSparkConfig::from_config(raw);
    if(draft.target_layers!=std::vector<std::int64_t>{37,38,39} || draft.gamma!=5 || draft.markov_rank!=256)
      throw std::runtime_error("checkpoint DSpark configuration differs");
    const auto target_before=raw.at("vision_config").at("num_hidden_layers").integer();
    const auto stages=draft.stage_config(raw);
    if(raw.at("vision_config").at("num_hidden_layers").integer()!=target_before)throw std::runtime_error("DSpark modified the target vision configuration");
    if(stages.at("n_routed_experts").integer()!=128 || stages.at("num_experts_per_tok").integer()!=3 ||
       !stages.at("engram_layer_ids").array().empty() || stages.at("vision_n_layers").integer()!=0)throw std::runtime_error("draft stage overrides differ");
    DeepseekV41Parameters parameters(raw,{0,8},at::Device(at::kMeta),nullptr,true);
    if(parameters.bindings().parameters.contains("model.embed_tokens.weight") ||
       parameters.bindings().parameters.contains("lm_head.weight") ||
       parameters.tensor("model.layers.0.main_proj.weight").size(1)!=15360 ||
       parameters.tensor("model.layers.2.mlp.experts.w13_weight").size(0)!=128)
      throw std::runtime_error("draft parameters duplicate vocabulary or use target expert geometry");
    for(const auto& [source,expected]:std::initializer_list<std::pair<const char*,const char*>>{
      {"mtp.2.markov_head.embed.weight","markov_head.markov_w1.weight"},
      {"mtp.2.markov_head.head.weight","markov_head.markov_w2.weight"},
      {"mtp.0.attn.wkv.weight","layers.0.attn.wkv.weight"},
      {"model.layers.0.attn.wkv.weight",""}, {"vision.layers.0.weight",""}})
      if(deepseek_v41_dspark_parameter_name(source)!=expected)throw std::runtime_error("draft checkpoint mapping differs");
    auto invalid=raw.object();auto body=invalid.at("text_config").object();
    body["dspark_target_layer_ids"]=json::Value(json::Value::Array{json::Value(std::int64_t{40})});
    invalid["text_config"]=json::Value(std::move(body));
    bool rejected=false;try{DeepseekV41DSparkConfig::from_config(json::Value(invalid));}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("invalid DSpark target layer accepted");
    std::cout<<"DSpark three-stage geometry, parameter sharing and checkpoint routing pass\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
