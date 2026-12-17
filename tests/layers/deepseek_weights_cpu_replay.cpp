#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include <iostream>
#include <set>
#include <cstdint>
using namespace qvac_grid;
int main(int argc,char** argv) {
  try {
    if(argc!=3 && argc!=4) throw std::runtime_error("usage: MODEL RANK [DEVICE]");
    auto config=DeepseekV4ModelConfig::from_model_directory(argv[1]);
    auto schema=DeepseekV4WeightSchema::from_model_directory(argv[1]);
    int rank=std::stoi(argv[2]);
    auto plan=DeepseekV4WeightLoader(argv[1],config,schema,rank,4).plan();
    DeepseekV4Weights weights(argv[1],config,rank,4,argc==4 ? at::Device(argv[3]) : at::Device(at::kCPU));
    std::set<std::int64_t> ratios;
    std::int64_t layer_limit = 1;
    for (std::int64_t layer = 0; layer < config.num_hidden_layers; ++layer)
      if (ratios.insert(config.compress_ratios.at(layer)).second) layer_limit = layer + 1;
    std::cerr << "target_layers=" << layer_limit << " compression_kinds=" << ratios.size() << '\n';
    weights.load_target(layer_limit);
    weights.load_dspark();
    std::set<std::string> names;
    for(const auto& slice:plan.weights)
      if(!slice.expert_id && weights.contains(slice.parameter_name)) names.insert(slice.parameter_name);
    for(const auto& name:names) {
      auto tensor=weights.tensor(name).cpu().contiguous();
      const auto* bytes=static_cast<const unsigned char*>(tensor.const_data_ptr());
      std::uint64_t hash=14695981039346656037ULL;
      auto n=tensor.numel()*tensor.element_size();
      for(std::int64_t i=0;i<n;++i){hash^=bytes[i];hash*=1099511628211ULL;}
      std::cout<<name<<' '<<tensor.scalar_type()<<' '<<tensor.sizes()<<' '<<hash<<'\n';
    }
    return 0;
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
