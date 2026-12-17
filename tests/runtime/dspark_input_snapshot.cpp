#include "qvac_grid/speculative/dspark_worker.h"
#include <ATen/Functions.h>
#include <iostream>
#include <stdexcept>
using namespace qvac_grid;
int main() {
  auto require=[](bool value){if(!value)throw std::runtime_error("DSpark round snapshot assertion");};
  std::vector<std::int64_t> slots{9,2,7},prefixes{0,63,128},anchors{12,31,42},greedy{1,0,-7};
  std::vector<float> temperatures{0.0F,0.75F,1e-5F};
  auto x=make_dspark_round_inputs(slots,prefixes,anchors,temperatures,greedy,4,5,6,at::kCPU);
  slots[0]=99;prefixes[1]=1;anchors[2]=1;greedy[0]=0;temperatures[1]=0;
  auto longs=[&](const at::Tensor& t,std::initializer_list<std::int64_t> values) {
    require(t.scalar_type()==at::kLong && t.is_contiguous() &&
        at::equal(t,at::tensor(std::vector<std::int64_t>(values),at::kLong)));
  };
  auto ints=[&](const at::Tensor& t,std::initializer_list<std::int32_t> values) {
    require(t.scalar_type()==at::kInt && t.is_contiguous() &&
        at::equal(t,at::tensor(std::vector<std::int32_t>(values),at::kInt)));
  };
  longs(x.requests,{9,2,7,0});longs(x.prefixes,{0,63,128,0});longs(x.anchors,{12,31,42,0});
  longs(x.draft_seq_lens,{5,68,133,5});longs(x.verify_seq_lens,{6,69,134,6});
  ints(x.prefix_lens,{0,63,128,0});ints(x.draft_extend_lens,{5,5,5,5});ints(x.verify_extend_lens,{6,6,6,6});
  require(x.temperatures.scalar_type()==at::kFloat && at::equal(x.temperatures,
      at::tensor(std::vector<float>{0.0F,0.75F,1e-5F,0.0F},at::kFloat)));
  require(x.greedy.scalar_type()==at::kBool && x.greedy[0].item<bool>() && !x.greedy[1].item<bool>() &&
      x.greedy[2].item<bool>() && !x.greedy[3].item<bool>());
  // Independent rounds cannot overwrite the storage retained by prior views.
  auto next=make_dspark_round_inputs(slots,prefixes,anchors,temperatures,greedy,3,2,3,at::kCPU);
  longs(x.requests,{9,2,7,0});longs(next.requests,{99,2,7});longs(next.verify_seq_lens,{3,4,131});
  for(int invalid=0;invalid<3;++invalid) {
    bool rejected=false;
    try {make_dspark_round_inputs(slots,prefixes,anchors,temperatures,greedy,invalid==0?2:3,
        invalid==1?0:2,invalid==2?std::int64_t{1}<<32:3,at::kCPU);}
    catch(const std::invalid_argument&){rejected=true;}
    require(rejected);
  }
  std::cout << "DSpark typed snapshot, padding, ownership and width validation pass\n";
}
