#include "qvac_grid/models/deepseek_v41/deepseek_v41_executable_model.h"
#include <iostream>
using namespace qvac_grid;
int main() {
  try {
    const auto layout=deepseek_v41_late_layer_layout({10,13},{5,4},2);
    const auto rows=at::tensor(layout.rows,at::kLong);
    const auto source=at::arange(27,at::kFloat).view({9,3});
    const auto expected=source.index_select(0,rows);
    // Stage order need not be layer order. Undefined slots are later taps;
    // they will capture the already-pruned decoder rows.
    for(const auto early:std::vector<std::vector<int>>{{0,1,2},{},{0},{1},{2},{0,2}}) {
      std::vector<at::Tensor> features(3);
      for(int i:early)features[i]=source+i*100;
      deepseek_v41_select_auxiliary_rows(features,rows);
      for(int i=0;i<3;++i)if(!features[i].defined())features[i]=expected+i*100;
      auto packed=at::cat(features,1);
      for(int i=0;i<3;++i)if(!at::equal(packed.narrow(1,i*3,3),expected+i*100))
        throw std::runtime_error("early/late auxiliary stage rows differ");
    }
    auto whole=deepseek_v41_late_layer_layout({10,13},{5,4},2,{true,false});
    std::vector<at::Tensor> mixed{source,{}};
    auto mixed_rows=at::tensor(whole.rows,at::kLong);
    deepseek_v41_select_auxiliary_rows(mixed,mixed_rows);
    if(!at::equal(mixed[0],source.index_select(0,mixed_rows)))
      throw std::runtime_error("prompt-logprob whole rows were pruned");
    bool rejected=false;
    try{deepseek_v41_select_auxiliary_rows(mixed,rows.to(at::kInt));}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected)throw std::runtime_error("invalid row indices accepted");
    std::cout<<"Early/late/mixed stage order, ragged chunk offsets and whole rows PASS\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
