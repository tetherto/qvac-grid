#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unordered_map>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=4)return 77;
  try {
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool());
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0);DeepseekAotOps ops(*package,0);TorchCheckpoint fixture(argv[1]);
    std::ifstream file(std::filesystem::path(argv[1])/"metadata.json");std::ostringstream text;text<<file.rdbuf();
    const auto metadata=json::parse(text.str());
    DeepseekHyperconnectionParams p{.hc_mult=metadata.at("hc_mult").integer(),
        .hidden_size=metadata.at("hidden_size").integer(),
        .rms_norm_eps=metadata.at("rms_norm_eps").number(),.hc_eps=metadata.at("hc_eps").number(),
        .post_mult_value=2.0,.sinkhorn_iters=metadata.at("sinkhorn_iters").integer()};
    const auto get=[&](const std::string& key){return fixture.view(key).cuda();};
    std::unordered_map<std::string,std::unique_ptr<DeepseekV4Hyperconnection>> selected,legacy;
    int checks=0,small_controls=0,large_differences=0;
    const auto equal=[](const at::Tensor& a,const at::Tensor& b) {
      return at::equal(a.cpu().contiguous().view(at::kByte),b.cpu().contiguous().view(at::kByte));
    };
    for(const auto& item:metadata.at("cases").array()) {
      const auto group=item.at("group").string();const auto rows=item.at("rows").integer();
      if(!selected.contains(group)) {
        for(const bool compensated:{false,true}) {
          auto value=std::make_unique<DeepseekV4Hyperconnection>(kernels,ops,get(group+".fn"),
              get(group+".scale"),get(group+".base"),get(group+".norm"),p,compensated,false,false);
          (compensated?selected:legacy).emplace(group,std::move(value));
        }
      }
      auto& hc=*selected.at(group);const auto prefix=group+"."+std::to_string(rows)+".";
      auto x=get(prefix+"0.x");
      const auto compare=[&](const DeepseekHcTriplet& actual,int iteration) {
        const auto key=prefix+std::to_string(iteration)+".";
        for(const auto& [name,tensor]:std::vector<std::pair<std::string,at::Tensor>>{
              {"pre",actual.pre},{"post",actual.post},{"comb",actual.combine}}) {
          if(!equal(tensor,fixture.view(key+name)))throw std::runtime_error("draft HC mismatch "+key+name);
          ++checks;
        }
      };
      auto result=hc.mix_stats(x);compare(result,0);
      const auto control=legacy.at(group)->mix_stats(x);
      for(const auto& [a,b]:std::vector<std::pair<at::Tensor,at::Tensor>>{
            {result.pre,control.pre},{result.post,control.post},{result.combine,control.combine}}) {
        const bool same=equal(a,b);
        if(rows<32) {
          if(!same)throw std::runtime_error("small-row HC changed");
          ++small_controls;
        } else large_differences+=!same;
      }
      at::cuda::CUDAGraph graph;
      graph.capture_begin();result=hc.mix_stats(x);graph.capture_end();
      for(int iteration=0;iteration<2;++iteration) {
        x.copy_(get(prefix+std::to_string(iteration)+".x"));graph.replay();compare(result,iteration);
      }
    }
    if(!checks || !small_controls)throw std::runtime_error("incomplete draft HC fixture");
    std::cout<<checks<<" exact pinned eager/changed-input graph outputs; "<<small_controls
             <<" unchanged small-row controls; "<<large_differences<<" legacy large-row differing tensors\n";
  }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
