#include "qvac_grid/models/deepseek_v41/deepseek_v41_cache_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=4 && argc!=5)return 77;
 try {
  auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
  PackageKernels kernels(package,0);DeepseekAotOps shared(*package,0);DeepseekV41CacheOps ops(kernels);TorchCheckpoint f(argv[1]);int checks=0;
  auto get=[&](const std::string& n){return f.view(n).cuda();};
  auto check=[&](const at::Tensor& x,const std::string& n){
   if(!at::equal(x.cpu().contiguous().view(at::kByte),f.view(n).contiguous().view(at::kByte)))throw std::runtime_error("cache mismatch "+n);++checks;};
  if(argc==5 && std::string(argv[4])=="--speculative-only") {
    for(auto ring:{8,16}) {
      const auto base="ring."+std::to_string(ring)+".";auto state=get(base+"state");
      for(int t=0;t<5;++t) {
        const auto key=base+std::to_string(t)+".";
        auto [pk,ps]=ops.extend_partners(get(key+"kv"),get(key+"score"),get(key+"req"),get(key+"pos"),get(key+"pad"),state,ring);
        check(pk,key+"partner_kv");check(ps,key+"partner_score");check(state,key+"state");
      }
    }
    std::cout<<checks<<" exact speculative C2 partner/state outputs including rejected suffix replacement\n";return 0;
  }
  for(auto rows:{0,1,7,129,4097}) {
   const auto p=std::to_string(rows)+".";
   auto keys=get(p+"keys"),loc=get(p+"loc"),cache=at::zeros_like(get(p+"cache"));
   ops.store_index(keys,cache,loc,64);check(cache,p+"cache");
   auto [data,scale]=ops.gather_index(cache,loc,64);check(data,p+"payload");check(scale,p+"scales");
   check(ops.dequant_index(cache,loc,64),p+"dequant");
   for(auto page:{128,256}) {
    auto base=p+std::to_string(page)+".";auto kv=get(base+"kv"),out=at::zeros_like(get(base+"cache"));
    ops.store_compressed(kv,out,loc,page);check(out,base+"cache");
    check(shared.dequantize_k_cache_paged(out,loc.to(at::kInt),page),base+"dequant");
   }
  }
  {
   constexpr auto fixture="7.";
   auto cache=get(std::string(fixture)+"cache");
   auto loc=get(std::string(fixture)+"loc");
   auto expected=f.view(std::string(fixture)+"dequant").contiguous();
   c10::cuda::getCurrentCUDAStream(kernels.device_index()).synchronize();
   c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false,kernels.device_index()));
   (void)ops.dequant_index(cache,loc,64);
   at::cuda::CUDAGraph graph;
   graph.capture_begin();
   auto out=ops.dequant_index(cache,loc,64);
   graph.capture_end();
   graph.replay();
   check(out,std::string(fixture)+"dequant");
   loc.copy_(loc.flip({0}));
   graph.replay();
   if(!at::equal(out.cpu().contiguous().view(at::kByte),expected.flip({0}).view(at::kByte)))
    throw std::runtime_error("captured FP4 index dequant did not read updated locations");
   ++checks;
  }
  auto state=get("pair.state");
  for(int t=0;t<6;++t) {
   auto p="pair."+std::to_string(t)+".";
   auto out=ops.decode_pair(get(p+"kv"),get(p+"score"),get(p+"pos"),get(p+"raw"),get(p+"loc"),get(p+"req"),state,2);
   check(out.pooled,p+"pooled");check(out.positions,p+"positions");check(out.locations,p+"locations");check(state,p+"state");
  }
  state=get("extend.state");
  for(int t=0;t<4;++t) {
   auto p="extend."+std::to_string(t)+".";
   auto [pk,ps]=ops.extend_partners(get(p+"kv"),get(p+"score"),get(p+"req"),get(p+"pos"),get(p+"pad"),state,2);
   check(pk,p+"partner_kv");check(ps,p+"partner_score");check(state,p+"state");
  }
  std::cout<<checks<<" byte-exact upstream cache and pair outputs\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
