#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_config.h"
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=4)return 77;
  try {
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0);DeepseekAotOps ops(*package,0);TorchCheckpoint f(argv[1]);
    std::ifstream file(std::filesystem::path(argv[1])/"config.json");std::ostringstream text;text<<file.rdbuf();
    auto c=json::parse(text.str());const auto tp=c.at("replay_tp").integer();
    DeepseekV41Parameters p(c,{0,tp},at::Device(at::kCUDA,0),&kernels,true);
    for(const auto& [name,param]:p.bindings().parameters)if(f.contains(name))param->data.copy_(f.view(name));
    p.linear("model.layers.0.main_proj").process_weights_after_loading();
    auto get=[&](const std::string& key){return f.view(key).cuda();};int checks=0;
    auto check=[&](const at::Tensor& actual,const std::string& key){
      if(!at::equal(actual.cpu().contiguous().view(at::kByte),f.view(key).contiguous().view(at::kByte)))
        throw std::runtime_error("DSpark affine mismatch "+key);
      ++checks;
    };
    const auto stage=DeepseekV41DSparkConfig::from_config(c).stage_config(c);
    for(int l=0;l<3;++l){
      const auto base="model.layers."+std::to_string(l)+".self_attn";
      for(const auto* suffix:{".wq_a",".wkv",".wq_b",".wo_b"})p.linear(base+suffix).process_weights_after_loading();
      DeepseekV41MqaProjections projection(p,stage,ops,l,{0,tp},get("freqs"),true);
      for(auto m:{5,6,18}) {
        auto key="stage."+std::to_string(l)+"."+std::to_string(m)+".";
        auto pos=get(key+"positions");auto q=projection.prepare(get(key+"input"),pos);
        check(q.q_lora,key+"q_lora");check(q.q,key+"q");check(q.kv_raw,key+"kv_raw");
        check(projection.project_kv(get(key+"context")),key+"context_kv");
        check(projection.project_output(get(key+"attention"),pos),key+"output");
      }
    }
    for(auto m:{5,6,18}) {
      const auto key="main."+std::to_string(m)+".";
      check(qvac_grid::rms_norm(ops.kernels(), p.linear("model.layers.0.main_proj").forward(get(key+"input")),p.tensor("model.layers.0.main_norm.weight"),c.at("rms_norm_eps").number()),key+"output");
    }
    std::cout<<checks<<" byte-exact original-MTP three-stage affine outputs\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
