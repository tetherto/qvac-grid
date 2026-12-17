#include "qvac_grid/models/deepseek_v4/deepseek_v4_non_expert_weights.h"
#include <iostream>
using namespace qvac_grid;
int main(int argc, char**) {
  try {
    if (argc > 1) {
      for (const auto& m : deepseek_v4_stacked_params_mapping())
        std::cout << m.param_name << " " << m.weight_name << " " << std::get<std::int64_t>(m.shard_id) << "\n";
      return 0;
    }
    int count=0;
    for(auto rank : {0,1,2,3}) for(bool reverse : {false,true}) {
      ModelWeights registry;
      auto packed=at::zeros({8,4}), compressor=at::zeros({8,4}), norm=at::zeros({4});
      registry.add("model.layers.0.mlp.shared_experts.gate_up_proj.weight",packed,
        [rank](Parameter& p,const at::Tensor& w,const LoadedShardId& shard) {
          auto id=std::get<std::int64_t>(shard);
          p.data.narrow(0,id*4,4).copy_(w.narrow(0,rank*4,4));
        });
      registry.require_shards("model.layers.0.mlp.shared_experts.gate_up_proj.weight", {std::int64_t{0}, std::int64_t{1}});
      registry.add("model.layers.0.self_attn.compressor.wkv_gate.weight",compressor);
      registry.add("model.layers.0.input_layernorm.weight",norm);
      std::vector<std::pair<std::string,at::Tensor>> inputs{
        {"model.layers.0.mlp.shared_experts.gate_proj.weight",at::arange(64).reshape({16,4}).to(at::kFloat)},
        {"model.layers.0.mlp.shared_experts.up_proj.weight",at::arange(64).reshape({16,4}).to(at::kFloat)+100},
        {"model.layers.0.self_attn.compressor.wkv.weight",at::ones({4,4})*2},
        {"model.layers.0.self_attn.compressor.wgate.weight",at::ones({4,4})*3},
        {"model.layers.0.input_layernorm.weight",at::ones({4})*4}};
      auto expected=at::cat({inputs[0].second.narrow(0,rank*4,4),inputs[1].second.narrow(0,rank*4,4)},0);
      if(reverse) std::reverse(inputs.begin(),inputs.end());
      deepseek_v4_load_non_expert_weights(registry,[&](auto&& visit) {
        for(auto& [name,value]:inputs) visit(name,[&]{return value;});
      });
      if(!at::equal(packed,expected) || !at::equal(compressor,at::cat({at::ones({4,4})*2,at::ones({4,4})*3},0)) || !at::equal(norm,at::ones({4})*4))
        throw std::runtime_error("non-expert weight mismatch");
      ++count;
    }
    for (const bool compressor : {false, true}) {
      ModelWeights registry;
      auto value = at::empty({8,4});
      const std::string prefix = compressor ? "model.layers.0.self_attn.compressor." :
          "model.layers.0.mlp.shared_experts.";
      const auto name = prefix + (compressor ? "wkv_gate.weight" : "gate_up_proj.weight");
      registry.add(name, value, [](Parameter&, const at::Tensor&, const LoadedShardId&) {});
      if (!compressor) registry.require_shards(name, {std::int64_t{0}, std::int64_t{1}});
      bool processed = false, rejected = false;
      registry.after_loading.push_back([&] { processed = true; });
      try {
        deepseek_v4_load_non_expert_weights(registry, [&](auto&& visit) {
          visit(prefix + (compressor ? "wkv.weight" : "gate_proj.weight"), [] { return at::ones({4,4}); });
        });
      } catch (const std::runtime_error& error) {
        rejected = std::string(error.what()).find("incomplete") != std::string::npos;
      }
      if (!rejected || processed) throw std::runtime_error("partial packed weight accepted");
    }
    {
      ModelWeights registry;
      bool rejected = false;
      try {
        deepseek_v4_load_non_expert_weights(registry, [&](auto&& visit) {
          visit("model.layers.0.mlp.experts.0.gate_proj.weight", [] {
            throw std::runtime_error("expert source was read"); return at::Tensor();
          });
        });
      } catch (const std::invalid_argument& error) {
        rejected = std::string(error.what()).find("expert weight passed") != std::string::npos;
      }
      if (!rejected) throw std::runtime_error("expert stream was not rejected");
    }
    std::cout<<"PASS "<<count<<" non-expert loader cases and 2 incomplete-stack rejections and expert-stream rejection\n";
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
