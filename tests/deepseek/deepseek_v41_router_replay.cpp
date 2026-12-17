#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if (argc != 4 && argc != 5) return 77;
  try {
    AotKernelPackage package(KernelManifest::from_file(argv[2]),argv[3]);
    DeepseekAotOps ops(package,0);
    TorchCheckpoint input(argv[1]);
    if(argc==5) {
      int checked=0;
      for(const auto rows:{1,7,33}) for(const auto dtype:{"i32","i64"}) {
        const auto key=std::to_string(rows)+"."+dtype;
        auto [weights,ids]=ops.sqrtsoftplus_topk(input.view(key+".logits").cuda(),
            input.view(key+".bias").cuda(),6,1.5,true,
            input.view(key+".bias_vl").cuda(),input.view(key+".input_ids").cuda(),129264,1e-20);
        if(!at::equal(weights.cpu().view(at::kByte),input.view(key+".weights").view(at::kByte)) ||
           !at::equal(ids.cpu(),input.view(key+".ids")))
          throw std::runtime_error("vision router mismatch: "+key);
        ++checked;
      }
      std::cout<<checked<<" byte-identical vision router cases\n";return 0;
    }
    int checked=0;
    for (const auto experts : {64,256,384})
      for (const auto rows : {1,7,33})
        for (const bool log1p : {false,true}) {
          const auto key=std::to_string(experts)+"."+std::to_string(rows)+"."+std::to_string(log1p);
          auto [weights,ids]=ops.sqrtsoftplus_topk(input.view(key+".logits").cuda(),
              input.view(key+".bias").cuda(),6,1.5,log1p);
          if (!at::equal(weights.cpu().view(at::kByte),input.view(key+".weights").view(at::kByte)) ||
              !at::equal(ids.cpu(),input.view(key+".ids")))
            throw std::runtime_error("router mismatch: "+key);
          ++checked;
        }
    std::cout << checked << " byte-identical router cases\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
