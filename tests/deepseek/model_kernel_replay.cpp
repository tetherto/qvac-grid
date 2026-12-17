#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram.h"
#include "qvac_grid/layers/engram.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/speculative/row_argmax.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <iostream>
#include <sstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=3)return 77;
  try {
    TorchCheckpoint fixture(argv[1]);
    const auto path=std::filesystem::path(argv[2])/"sm90/deepseek_v41_tp8/manifest.json";
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(path),path.parent_path());
    PackageKernels kernels(package,0);DeepseekAotOps ops(*package,0);
    c10::cuda::CUDAStreamGuard guard(c10::cuda::getStreamFromPool());
    std::ifstream file(std::filesystem::path(argv[1])/"cases.json");
    std::ostringstream text;text<<file.rdbuf();int checks=0;
    const auto cases=json::parse(text.str());
    for(const auto& c:cases.array()) {
      const auto name=c.at("name").string(),kind=c.at("kind").string();
      auto get=[&](const std::string& field){return fixture.view(name+"."+field).cuda();};
      auto x=get("0.x"),w=get("w"),s=get("s");
      at::Tensor base,lens,out;
      std::unique_ptr<EngramEmbedding> embedding;
      if(kind=="head")base=get("base");
      if(kind=="gather") {
        embedding=std::make_unique<EngramEmbedding>(0,w.size(0),w.size(1),x.device(),
            EngramConfig{"gpu","none","all_reduce"},nullptr);
        embedding->weight.copy_(w);embedding->scale.copy_(s);
      }
      if(kind=="scatter") {
        lens=get("0.lens");out=at::empty({lens.numel()*c.at("stride").integer(),x.size(1)},x.options());
      }
      auto run=[&]() -> at::Tensor {
        if(kind=="gather")return deepseek_v41_engram_gather(kernels,w,s,x.flatten(),0,c.at("sort").boolean());
        if(kind=="head")return ops.hc_head(x,w,s,base,1e-6,1e-6);
        if(kind=="tiny")return ops.tiny_router_gemm(x,w);
        if(kind=="argmax")return speculative_row_argmax(kernels,x);
        ops.scatter_compact_to_strided(x,lens,out,c.at("stride").integer(),-17);
        return out;
      };
      auto check=[&](const at::Tensor& actual,int i,const char* consumer) {
        auto expected=fixture.view(name+"."+std::to_string(i)+".expected");
        if(!at::equal(actual.cpu().contiguous().view(at::kByte),expected.contiguous().view(at::kByte)))
          throw std::runtime_error(name+" "+consumer+" target mismatch iteration "+std::to_string(i));
        ++checks;
      };
      // Local and shared Engram consumers use the same source-bound oracle.
      for(int consumer=0;consumer<(kind=="gather"?2:1);++consumer) {
        const bool shared=consumer==1;
        auto invoke=[&](){return shared?embedding->forward(kernels,x,[](at::Tensor&){}).flatten(0,1):run();};
        x.copy_(get("0.x"));if(lens.defined())lens.copy_(get("0.lens"));
        check(invoke(),0,shared?"shared":"model");
        at::cuda::CUDAGraph graph;graph.capture_begin();auto result=invoke();graph.capture_end();
        for(int i=1;i<3;++i) {
          x.copy_(get(std::to_string(i)+".x"));
          if(lens.defined())lens.copy_(get(std::to_string(i)+".lens"));
          graph.replay();check(result,i,shared?"shared":"model");
        }
      }
    }
    std::cout<<checks<<" exact T DeepSeek consumer tensor/graph comparisons\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
