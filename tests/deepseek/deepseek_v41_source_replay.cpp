#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_source_layer.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=4)return 77;
 try {
  c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool());
  auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);PackageKernels kernels(package,0);
  TorchCheckpoint f(argv[1]);std::ifstream file(std::filesystem::path(argv[1])/"config.json");std::ostringstream text;text<<file.rdbuf();auto config=json::parse(text.str());
  DeepseekV41Parameters params(config,{0,1},at::Device(at::kCUDA,0),&kernels);
  for(const auto& [name,param]:params.bindings().parameters)if(f.contains(name))param->data.copy_(f.view(name));
  DeepseekV41PoolOptions options;options.compress_ratios={config.at("compress_ratios").array()[0].integer()};options.kv_source_layer_ids={0};
  if(config.object().contains("test_draft_tokens"))options.speculative_num_draft_tokens=config.at("test_draft_tokens").integer();
  options.head_dim=512;options.rope_dim=64;options.index_head_dim=128;options.window=128;
  DeepseekV41PoolSizes sizes;sizes.full_tokens=2048;sizes.swa_tokens=512;sizes.max_running_requests=4;sizes.c2_state_rows=14;
  if(options.speculative_num_draft_tokens)sizes.c2_state_rows=(6*get_compress_state_ring_size(2,options.speculative_num_draft_tokens)+2)/2*2;
  DeepseekV41KvPool pool(options,sizes,at::Device(at::kCUDA,0));
  auto get=[&](const std::string& n){return f.view(n).cuda();};int checks=0;
  DeepseekV41SourceLayer writer(params,config,kernels,pool,0,256,get("freqs"));
  // Recorded deviation: native low-ratio index K pools keep FP8 keys and one
  // fp32 scale per token (index_head_dim + 4 bytes) instead of FP4 keys with
  // ue8m0 scales (index_head_dim / 2 + index_head_dim / 32 bytes). The *.index
  // pages are not byte-comparable: only their page count and row widths are
  // checked. Every other output stays byte-exact.
  int index_deviations=0;
  auto index_deviation=[&](const at::Tensor& value,const std::string& name){
   if(name.size()<5||name.compare(name.size()-5,5,"index"))return false;
   const auto expected=f.view(name);const auto d=options.index_head_dim,fp4=d/2+d/32,fp8=d+4;
   const auto page=expected.dim()==2?expected.size(1)/fp4:0;
   if(!page||value.dim()!=2||value.scalar_type()!=at::kByte||expected.scalar_type()!=at::kByte||
      value.size(0)!=expected.size(0)||expected.size(1)!=page*fp4||value.size(1)!=page*fp8)
     throw std::runtime_error("index pages outside the recorded FP8 index-cache deviation: "+name);
   ++index_deviations;return true;};
  auto check=[&](const at::Tensor& value,const std::string& name){if(index_deviation(value,name))return;if(!at::equal(value.cpu().contiguous().view(at::kByte),f.view(name).contiguous().view(at::kByte)))throw std::runtime_error("source mismatch "+name);++checks;};
  if(config.object().contains("test_draft_tokens")) {
   std::ifstream cases(std::filesystem::path(argv[1])/"cases.txt");
   std::string key,mode;std::int64_t draft;
   while(cases>>key>>mode>>draft) {
    const auto p=key+".";
    auto x=get(p+"x"),req=get(p+"req"),pos=get(p+"pos"),raw=get(p+"raw"),out=get(p+"out");
    auto start=mode=="extend"?get(p+"start"):at::Tensor{};
    auto lengths=mode=="extend"?get(p+"lengths"):at::Tensor{};
    auto reset=[&] {
      pool.indexer_buffer(0).zero_();pool.compressed_buffer(0).zero_();
      if(options.compress_ratios[0]==2)pool.pair_state(0).copy_(get(p+"initial_state"));
    };
    auto compare=[&](const std::string& suffix) {
      check(pool.indexer_buffer(0).slice(0,1),p+suffix+"index");
      check(pool.compressed_buffer(0).slice(0,1),p+suffix+"cache");
      if(options.compress_ratios[0]==2)check(pool.pair_state(0),p+suffix+"state");
    };
    auto invoke=[&]{writer.forward(x,req,pos,raw,out,mode=="decode",draft,start,lengths);};
    reset();invoke();compare("");reset();
    at::cuda::CUDAGraph graph;graph.capture_begin();invoke();graph.capture_end();
    graph.replay();compare("");
    x.copy_(get(p+"replay.x"));req.copy_(get(p+"replay.req"));pos.copy_(get(p+"replay.pos"));
    raw.copy_(get(p+"replay.raw"));out.copy_(get(p+"replay.out"));
    if(start.defined()) {start.copy_(get(p+"replay.start"));lengths.copy_(get(p+"replay.lengths"));}
    graph.replay();compare("replay.");
   }
   if(!checks)throw std::runtime_error("no fused source cases");
   std::cout<<"RECORDED DEVIATION fp8_low_ratio_index_cache: "<<index_deviations<<" *.index page checks skipped (native FP8 keys + fp32 scale, upstream FP4)\n";
   std::cout<<checks<<" byte-exact fused source eager/graph checks\n";return 0;
  }
  for(int step=0;step<4;++step) {
   const auto p=std::to_string(step)+".";
   writer.forward(get(p+"x"),get(p+"req"),get(p+"pos"),get(p+"raw"),get(p+"out"),step>=2);
   // Reserved page zero may have several masked writers; no live read uses it.
   check(pool.indexer_buffer(0).narrow(0,1,16),p+"index");
   check(pool.compressed_buffer(0).narrow(0,1,8),p+"cache");
   if(options.compress_ratios[0]==2)check(pool.pair_state(0),p+"state");
  }
  std::cout<<"RECORDED DEVIATION fp8_low_ratio_index_cache: "<<index_deviations<<" *.index page checks skipped (native FP8 keys + fp32 scale, upstream FP4)\n";
  std::cout<<checks<<" byte-exact upstream source-layer outputs\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
