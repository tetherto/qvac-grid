#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include <cmath>
#include "qvac_grid/models/deepseek_v41/deepseek_v41_sparse_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <iostream>
#include <fstream>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=4 && argc!=5)return 77;
 try {
  auto pkg=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
  PackageKernels kernels(pkg,0);DeepseekAotOps ops(*pkg,0);FlashMlaAot flash(*pkg,0);
  TorchCheckpoint f(argv[1]);int checks=0;
  auto get=[&](const std::string& n){return f.view(n).cuda();};
  if(argc==5) {
   auto optional=[&](const std::string& n){return f.contains(n)?get(n):at::Tensor{};};
   std::ifstream cases(std::filesystem::path(argv[1])/"cases.txt");
   std::string prefix,kind;double scale;std::int64_t dim;int failed=0;
   while(cases>>prefix>>kind>>scale>>dim) {
    prefix+='.';at::Tensor output;
    if(kind=="prefill") {
     output=flash.sparse_prefill(get(prefix+"q"),get(prefix+"kv"),get(prefix+"indices"),scale,dim,
       optional(prefix+"attn_sink"),optional(prefix+"topk_length"))[0];
    } else if(kind=="decode") {
     output=flash.sparse_decode(get(prefix+"q"),get(prefix+"k_cache"),get(prefix+"indices"),
       optional(prefix+"topk_length"),optional(prefix+"attn_sink"),{},{},
       optional(prefix+"extra_k_cache"),optional(prefix+"extra_indices_in_kvcache"),
       optional(prefix+"extra_topk_length"),dim,scale).output;
    } else throw std::runtime_error("unknown FlashMLA fixture mode");
    auto actual=output.cpu(),expected=f.view(prefix+"output");
    const bool exact=at::equal(actual.contiguous().view(at::kByte),expected.contiguous().view(at::kByte));
    std::cout<<prefix<<kind<<" exact="<<exact<<" max_abs="
             <<(actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<float>()<<'\n';
    ++checks;failed+=!exact;
   }
   return checks && !failed ? 0 : 1;
  }
  auto vec=[&](const std::string& n){auto t=f.view(n).to(at::kLong).contiguous();return std::vector<std::int64_t>(t.data_ptr<std::int64_t>(),t.data_ptr<std::int64_t>()+t.numel());};
  auto check=[&](const at::Tensor& x,const std::string& n){if(!at::equal(x.cpu().contiguous().view(at::kByte),f.view(n).contiguous().view(at::kByte)))throw std::runtime_error("sparse attention mismatch: "+n);++checks;};
  DeepseekV4AttnBackend backend;ForwardContextScope context({backend});ForwardBatch batch;
  for(int c=0;c<4;++c) {
   auto p=std::to_string(c)+".";
   auto q=get(p+"q");RadixAttention layer(q.size(1),q.size(2),1.0/std::sqrt(q.size(2)),1,0);
   DeepseekV41SparsePrefill meta(kernels,ops,vec(p+"seq"),vec(p+"extend"),get(p+"pos"),get(p+"req"),get(p+"table"),get(p+"mapping"),128,256);
   check(meta.swa_slots(),p+"swa_slots");
   for(int r=0;r<3;++r) {
    auto b=p+std::to_string(r)+".";auto pages=get(p+"pages"),raw=get(b+"raw");
    if(r)check(meta.compressed(r,pages).slots,b+"slots");
    auto [idx,lens]=meta.indices(r,pages,raw);check(idx,b+"indices");check(lens,b+"lens");
    for(int rep=0;rep<2;++rep) {
     check(meta.forward(flash,get(p+"q"),get(p+"sink"),get(p+"swa"),r?get(b+"cache"):at::Tensor{},r,pages,raw,layer,batch),b+"output");
    }
    {
     // Zero-padded Q: the projection writes the real heads into one zeroed
     // kernel-width buffer that every layer of the forward reuses.
     AttentionHeadPadding prefill_padding;
     auto q=get(p+"q"),sink=get(p+"sink");
     const auto kernel_heads=(q.size(1)+63)/64*64;
     auto padded_sink=AttentionHeadPadding::sink(sink,kernel_heads);
     for(int rep=0;rep<2;++rep) {
      auto real=prefill_padding.output(q,kernel_heads).narrow(1,0,q.size(1));
      real.copy_(q);
      check(meta.forward(flash,real,sink,get(p+"swa"),r?get(b+"cache"):at::Tensor{},r,pages,raw,layer,batch,
          &prefill_padding,padded_sink),b+"output");
     }
    }
    DeepseekV41DecodeSchedule schedule;
    check(deepseek_v41_sparse_decode(flash,get(p+"dq"),get(p+"sink"),get(p+"swa"),get(p+"si"),get(p+"sl"),256,
        r?get(b+"cache"):at::Tensor{},r?get(b+"di"):at::Tensor{},r?get(b+"dl"):at::Tensor{},r,schedule,layer,batch),b+"decode");
    AttentionHeadPadding padding;
    auto dq=get(p+"dq"),sink=get(p+"sink");
    auto padded_sink=AttentionHeadPadding::sink(sink,(dq.size(1)+63)/64*64);
    for(int rep=0;rep<2;++rep)
      check(deepseek_v41_sparse_decode(flash,dq,sink,get(p+"swa"),get(p+"si"),get(p+"sl"),256,
          r?get(b+"cache"):at::Tensor{},r?get(b+"di"):at::Tensor{},r?get(b+"dl"):at::Tensor{},r,schedule,
          layer,batch,&padding,padded_sink),b+"decode");
   }
  }
  std::cout<<checks<<" byte-exact sparse metadata and attention outputs\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
