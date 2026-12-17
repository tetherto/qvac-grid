#include "qvac_grid/layers/attention/attention_head_padding.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAFunctions.h>
#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool ok) {if(!ok)throw std::runtime_error("attention padding mismatch");}
void check(const at::Tensor& actual,const at::Tensor& q,std::int64_t heads) {
  require(at::equal(actual,at::constant_pad_nd(q,{0,0,0,heads-q.size(1)},0)));
}
void eager(const at::Device& device) {
  AttentionHeadPadding padding;
  auto opts=at::TensorOptions().device(device);
  for(auto dtype:{at::kFloat,at::kBFloat16}) {
    for(auto rows:{1,7,33})for(auto heads:{2,5}) {
      auto q=at::full({rows,heads,8},3,opts.dtype(dtype));
      auto first=padding.query(q,8);check(first,q,8);
      q.fill_(-7);auto next=padding.query(q,8);
      require(next.data_ptr()==first.data_ptr());check(next,q,8);
      // A smaller real-head count must not expose the preceding query's heads.
      auto short_q=q.narrow(1,0,1);check(padding.query(short_q,8),short_q,8);
      auto sink=at::full({heads},-2,opts.dtype(dtype));
      require(at::equal(AttentionHeadPadding::sink(sink,8),at::constant_pad_nd(sink,{0,8-heads},0)));
    }
  }
  auto q=at::ones({2,3,4},opts);require(padding.query(q,3).data_ptr()==q.data_ptr());
  bool rejected=false;try{padding.query(q,2);}catch(const std::invalid_argument&){rejected=true;}
  require(rejected);
}
void graph() {
  c10::cuda::CUDAGuard guard(0);
  auto stream=c10::cuda::getStreamFromPool();c10::cuda::CUDAStreamGuard stream_guard(stream);
  auto q=at::ones({7,5,16},at::TensorOptions().device(at::kCUDA).dtype(at::kBFloat16));
  AttentionHeadPadding padding;
  auto warmed=padding.query(q,8);
  at::cuda::CUDAGraph graph;graph.capture_begin();auto captured=padding.query(q,8);graph.capture_end();
  require(captured.data_ptr()==warmed.data_ptr());
  for(float value:{-4.f,11.f}) {
    q.fill_(value);graph.replay();check(captured,q,8);
  }
  bool rejected=false;
  try{padding.query(at::ones({8,5,16},q.options()),8);}catch(const std::runtime_error&){rejected=true;}
  require(rejected);
  AttentionHeadPadding moved=std::move(padding);q.fill_(5);check(moved.query(q,8),q,8);
}
}
int main(int argc,char**) {
  try {
    if(argc>1) {
      if(c10::cuda::device_count()==0)return 77;
      eager(at::Device(at::kCUDA,0));graph();
    } else eager(at::Device(at::kCPU));
    std::cout<<"attention padding values, reuse and capture lifecycle pass\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
