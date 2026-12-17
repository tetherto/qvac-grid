#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=4 && argc!=5) return 77;
  try {
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0); DeepseekAotOps ops(*package,0);
    TorchCheckpoint fixture(argv[1]);
    std::ifstream file(std::filesystem::path(argv[1])/"config.json");
    std::ostringstream text; text<<file.rdbuf(); auto config=json::parse(text.str());
    const int tp=argc==5?config.at("replay_tp").integer():1;
    DeepseekV41Parameters params(config,{0,tp},at::Device(at::kCUDA,0),&kernels);
    for(const auto& [name,param]:params.bindings().parameters)
      if(fixture.contains(name)) {
        auto value=fixture.view(name);
        if(name.ends_with(".wo_a.weight") && fixture.contains("model.layers.0.self_attn.wo_a.scale"))
          value=deepseek_v41_dequant_fp8(value,fixture.view("model.layers.0.self_attn.wo_a.scale"));
        param->data.copy_(value);
      }
    const std::string base="model.layers.0.self_attn";
    for(const auto* suffix:{".wqkv_a",".wq_b",".wo_b"}) params.linear(base+suffix).process_weights_after_loading();
    auto get=[&](const std::string& key){return fixture.view(key).cuda();};
    DeepseekV41MqaProjections projections(params,config,ops,0,{0,tp},get("freqs"));
    int checks=0;
    std::vector<std::string> cases;
    if(argc==5) {
      std::ifstream input(std::filesystem::path(argv[1])/"cases.txt");
      std::string key;while(input>>key)cases.push_back(key);
    } else cases={"1","7","33","129"};
    if(cases.empty())throw std::runtime_error("empty projection replay");
    for(const auto& item:cases) {
      const auto key=item+".";
      auto compare=[&](const std::string& name,const at::Tensor& actual) {
        auto expected=fixture.view(key+name);
        if(!at::equal(actual.cpu().contiguous().view(at::kByte),expected.contiguous().view(at::kByte)))
          throw std::runtime_error("projection mismatch: "+key+name);
        ++checks;
      };
      auto positions=get(key+"positions");
      auto prepared=projections.prepare(get(key+"input"),positions,argc==4);
      compare("q_lora",prepared.q_lora); compare("q",prepared.q);
      compare("kv_raw",prepared.kv_raw); if(argc==4)compare("kv",prepared.kv);
      compare("output",projections.project_output(get(key+"attention"),positions));
    }
    std::cout<<checks<<" byte-identical V4.1 MQA projection outputs\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
