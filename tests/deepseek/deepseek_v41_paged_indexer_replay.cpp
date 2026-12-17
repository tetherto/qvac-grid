#include "qvac_grid/models/deepseek_v41/deepseek_v41_paged_indexer.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=4)return 77;
 try {
  auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
  PackageKernels kernels(package,0);DeepseekAotOps ops(*package,0);DeepseekV41PagedIndexer indexer(kernels,ops);
  TorchCheckpoint fixture(argv[1]);int checks=0;
  auto get=[&](const std::string& n){return fixture.view(n).cuda();};
  auto check=[&](const at::Tensor& x,const std::string& name) {
   if(!at::equal(x.cpu(),fixture.view(name)))throw std::runtime_error("paged indexer mismatch: "+name);
   ++checks;
  };
  for(int c=0;c<24;++c) {
   const auto p=std::to_string(c)+".";
   auto q=get(p+"q"),w=get(p+"w"),req=get(p+"req"),table=get(p+"table"),lens=get(p+"lens"),cache=get(p+"cache");
   const auto ratio=fixture.view(p+"ratio").item<std::int64_t>(),width=fixture.view(p+"scores").size(1);
   auto plan=indexer.plan(lens);
   auto scores=indexer.scores(q,w,req,table,lens,cache,64,width,ratio);
   auto visible=at::arange(width,lens.options()).unsqueeze(0)<lens.unsqueeze(1);
   check(scores.masked_fill(~visible,0),p+"scores");
   // Atomic top-k output order is unspecified: compare sorted block ids. Fixtures
   // have distinct scores at the boundary; finish sorts token indices itself.
   auto blocks=indexer.publish_blocks(scores,lens,3);
   check(std::get<0>(blocks.sort(-1)),p+"blocks");
   auto mask=indexer.block_mask(blocks,width);check(mask,p+"mask");
   auto raw=at::empty({q.size(0),17},lens.options());
   auto pages=indexer.select(scores,lens,req,table,plan,ratio,17,false,raw);
   check(raw,p+"raw");check(pages,p+"pages");
   auto masked_plan=indexer.plan(lens);
   auto masked=indexer.scores(q,w,req,table,lens,cache,64,width,ratio,mask);
   check(masked.masked_fill(~visible,0),p+"masked_scores");
   auto masked_pages=indexer.select(masked,lens,req,table,masked_plan,ratio,17,true,raw);
   check(raw,p+"masked_raw");check(masked_pages,p+"masked_pages");
   // Caller supplied selection tests padding rows and raw writeback separately.
   auto padded=at::empty({q.size(0)+2,32},lens.options()),padded_raw=at::empty_like(padded);
   indexer.finish(get(p+"indices"),scores,lens,req,table,padded,padded_raw,ratio,true);
   check(padded,p+"finish_pages");check(padded_raw,p+"finish_raw");
  }
  std::cout<<checks<<" exact upstream paged indexer outputs\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
