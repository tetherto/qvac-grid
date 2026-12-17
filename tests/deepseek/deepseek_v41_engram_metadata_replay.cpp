#include "qvac_grid/models/deepseek_v41/deepseek_v41_engram_metadata.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=5 && argc!=6)return 77;
 try {
  auto pkg=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[3]),argv[4]);PackageKernels kernels(pkg,0);
  auto history=deepseek_v41_load_engram_history(kernels,argv[2],4);
  TorchCheckpoint f(argv[1]);auto get=[&](const std::string& n){return f.view(n).cuda();};int checks=0;
  auto check=[&](const at::Tensor& t,const std::string& n){if(!at::equal(t.cpu(),f.view(n)))throw std::runtime_error("Engram metadata mismatch "+n);++checks;};
  history->restore(1,{1,2,3});history->restore(2,{8,9});
  if(argc==6 && std::string(argv[5])=="--verify-only") {
    history->restore(3,{7});
    for(int t=0;t<3;++t) {
      if(t==2)history->release(1);
      const auto key=std::to_string(t)+".";
      auto v=history->verify(get(key+"ids"),get(key+"pos"),get(key+"slots"),get(key+"starts"),get(key+"loc"));
      check(v.hashes,key+"hash");check(history->history(),key+"before");
      history->commit_verified(v,get(key+"commits"));check(history->history(),key+"history");
    }
    std::cout<<checks<<" exact DSpark Engram verify/partial commit/no-progress/padding/reuse outputs\n";return 0;
  }
  auto slots=get("slots");
  auto out=history->extend(get("extend.ids"),get("extend.pos"),slots,get("starts"),get("lengths"),get("extend.loc"),5);
  check(out,"extend.hash");check(history->history(),"extend.history");
  out=history->decode(get("decode.ids"),get("decode.pos"),slots,get("decode.loc"));
  check(out,"decode.hash");check(history->history(),"decode.history");
  history->release(1);check(history->history(),"released");
  // Scheduler snapshots override stale slot rows after a prefix hit/retraction.
  out=history->extend(get("extend.ids"),get("extend.pos"),slots,get("starts"),get("lengths"),get("extend.loc"),5,get("snapshot.predecessors"));
  check(out,"snapshot.hash");check(history->history(),"snapshot.history");
  std::cout<<checks<<" checkpoint-bound Engram metadata/history comparisons\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
