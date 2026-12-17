#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_compressor.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
#include <fstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if (argc!=4 && argc!=5) return 77;
  try {
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    PackageKernels kernels(package,0); TorchCheckpoint input(argv[1]);
    auto get=[&](const std::string& key){return input.view(key).cuda();};
    if(argc==5) {
      std::ifstream metadata(std::filesystem::path(argv[1])/"shape.txt");
      int ratio;double eps;metadata>>ratio>>eps;
      if(!metadata)throw std::runtime_error("invalid compressor fixture shape");
      DeepseekV41Compressor c(kernels,get("wkv"),ratio==2?get("wgate"):at::Tensor{},get("norm"),ratio,eps);
      std::ifstream cases(std::filesystem::path(argv[1])/"cases.txt");
      std::string key;int checked=0,failed=0;
      while(cases>>key) {
        key+='.';
        auto compare=[&](const std::string& name,const at::Tensor& v) {
          auto actual=v.cpu(),expected=input.view(key+name);
          const bool exact=at::equal(actual.contiguous().view(at::kByte),expected.contiguous().view(at::kByte));
          std::cout<<key<<name<<" exact="<<exact<<" max_abs="
                   <<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
          ++checked;failed+=!exact;
        };
        auto [kv,score]=c.project(get(key+"x"));compare("kv",kv);
        if(ratio==2)compare("score",score);
        compare("finished",c.finish(get(key+"norm_input")));
      }
      return checked && !failed ? 0 : 1;
    }
    int checks=0;
    for (auto dim:{64,128,512}) for (auto ratio:{1,2}) {
      const auto key=std::to_string(dim)+"."+std::to_string(ratio)+".";
      DeepseekV41Compressor c(kernels,get(key+"wkv"),ratio==2 ? get(key+"wgate") : at::Tensor{},get(key+"norm"),ratio,1e-20);
      for (auto rows:{2,8,34,128}) {
        const auto prefix=key+std::to_string(rows)+".";
        auto [kv,score]=c.project(get(prefix+"x"));
        const auto compare=[&](const std::string& name,const at::Tensor& v){
          if (!at::equal(v.cpu().view(at::kByte),input.view(prefix+name).view(at::kByte)))
            throw std::runtime_error("compressor mismatch: "+prefix+name);
          ++checks;
        };
        compare("kv",kv);
        if (ratio==2) {
          compare("score",score);
          kv=c.pool_pairs(kv.reshape({rows/2,2,dim}),score.reshape({rows/2,2,dim}));
          compare("pooled",kv);
        }
        compare("finished",c.finish(kv));
      }
    }
    std::cout<<checks<<" byte-identical compressor outputs\n";
  } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
