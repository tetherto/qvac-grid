#include "qvac_grid/models/deepseek_v41/deepseek_v41_index_selection.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
#include <limits>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=3) return 77;
 try {
  TorchCheckpoint ckpt(argv[1]); const at::Device device(argv[2]);
  auto get=[&](const std::string& n){return ckpt.view(n).to(device);};
  int checks=0;
  for(int i=0;i<96;++i) {
   const auto p=std::to_string(i)+".";
   auto s=get(p+"scores"),lens=get(p+"lens"),slots=get(p+"slots");
   auto mask=deepseek_v41_candidate_blocks(s,lens,3,8);
   auto selected=deepseek_v41_select_indices(s,lens,slots,17,mask);
   auto plain=deepseek_v41_select_indices(s,lens,slots,17);
   for(const auto& [name,value]:std::vector<std::pair<std::string,at::Tensor>>{
      {"mask",mask},{"selected",selected.slots},{"raw",selected.positions},
      {"plain",plain.slots},{"plain_raw",plain.positions}}) {
    if(!at::equal(value.cpu(),ckpt.view(p+name))) throw std::runtime_error("selection mismatch "+p+name);
    ++checks;
   }
   const auto keys=s.size(1),page_size=std::int64_t{8},topk=std::int64_t{65};
   const auto pages=(keys+page_size-1)/page_size;
   auto table=at::arange(s.size(0)*pages,s.options().dtype(at::kInt))
       .view({s.size(0),pages}).flip({1})+2;
   const auto positions=at::arange(keys,slots.options());
   const auto physical=table.index_select(1,at::floor_divide(positions,page_size)).to(at::kLong)
       *page_size+at::remainder(positions,page_size);
   const auto full_reference=deepseek_v41_select_indices(s,lens,physical,topk);
   const auto full=deepseek_v41_select_all_indices(lens.to(at::kInt),table,keys,page_size,topk);
   if(!at::equal(full.slots,at::constant_pad_nd(full_reference.slots,{0,128-keys},-1)) ||
      !at::equal(full.positions,at::constant_pad_nd(full_reference.positions,{0,topk-keys},-1)))
     throw std::runtime_error("full selection mismatch "+p);
   ++checks;
   // Candidate layers (DeepseekV4AttnBackend::index): when the keys fit the
   // top-k and every visible block fits the candidate budget, the
   // candidate-restricted selection is select-all. Serving scores are finite
   // within a row's length and -inf beyond it.
   const std::int64_t block=4,budget=(keys+block-1)/block;
   auto scored=at::randn(s.sizes(),s.options().dtype(at::kFloat)).masked_fill(
       at::arange(keys,lens.options()).unsqueeze(0)>=lens.unsqueeze(1),
       -std::numeric_limits<float>::infinity());
   const auto blocks=deepseek_v41_candidate_blocks(scored,lens,budget,block);
   const auto restricted=deepseek_v41_select_indices(scored,lens,physical,topk,blocks,block);
   if(!at::equal(full.slots,at::constant_pad_nd(restricted.slots,{0,128-restricted.slots.size(1)},-1)) ||
      !at::equal(full.positions,at::constant_pad_nd(restricted.positions,{0,topk-restricted.positions.size(1)},-1)))
     throw std::runtime_error("candidate select-all mismatch "+p);
   ++checks;
  }
  const auto ints=at::TensorOptions().device(device).dtype(at::kInt);
  const auto empty=deepseek_v41_select_all_indices(at::zeros({2},ints),at::empty({2,0},ints),0,8,19);
  if(!at::equal(empty.slots,at::full({2,64},-1,ints)) ||
     !at::equal(empty.positions,at::full({2,19},-1,ints)))
    throw std::runtime_error("zero visible keys must produce only padding");
  ++checks;
  std::cout<<checks<<" exact upstream candidate/selection outputs on "<<device<<'\n';
 } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
