#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include <fstream>
#include <optional>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
 if(argc!=4)return 77;
 try {
  auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);PackageKernels kernels(package,0);
  DeepseekAotOps ops(*package,0);FlashMlaAot flash(*package,0);
  TorchCheckpoint f(argv[1]);std::ifstream file(std::filesystem::path(argv[1])/"config.json");std::ostringstream text;text<<file.rdbuf();auto config=json::parse(text.str());
  DeepseekV41Parameters params(config,{0,1},at::Device(at::kCUDA,0),&kernels);
  for(const auto& [name,param]:params.bindings().parameters)if(f.contains(name))param->data.copy_(f.view(name));
  for(const auto* suffix:{".wqkv_a",".wq_b",".wo_b",".indexer.wq_b"})params.linear(std::string("model.layers.0.self_attn")+suffix).process_weights_after_loading();
  DeepseekV41PoolOptions options;options.compress_ratios={config.at("compress_ratios").array()[0].integer()};options.kv_source_layer_ids={0};
  options.head_dim=512;options.rope_dim=64;options.index_head_dim=128;options.window=128;
  DeepseekV41PoolSizes sizes;sizes.full_tokens=2048;sizes.swa_tokens=512;sizes.max_running_requests=4;sizes.c2_state_rows=14;
  auto get=[&](const std::string& n){return f.view(n).cuda();};int checks=0,stream_checks=0;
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
  auto vec=[&](const std::string& n){auto t=f.view(n).to(at::kLong).contiguous();return std::vector<std::int64_t>(t.data_ptr<std::int64_t>(),t.data_ptr<std::int64_t>()+t.numel());};
  {
   DeepseekV41KvPool pool(options,sizes,at::Device(at::kCUDA,0));bool rejected=false;
   try { DeepseekV4AttnBackend unsupported(params,config,kernels,ops,flash,pool,{0,1},512,get("freqs"),get("freqs")); }
   catch(const std::invalid_argument& e) { rejected=std::string(e.what()).find("no packaged fused KV")!=std::string::npos; }
   if(!rejected)throw std::runtime_error("unsupported KV store page size was not rejected at construction");
  }
  // The second pass runs the decode steps in capture mode with a side-stream
  // envelope covering them (prepare_low_ratio_multi_stream, the path a
  // package's low_ratio_stream_policy enables for captured decode and
  // target-verify batches) and must produce the same bytes.
  for(const bool streams:{false,true}) {
   DeepseekV41KvPool pool(options,sizes,at::Device(at::kCUDA,0));
   DeepseekV4AttnBackend backend(params,config,kernels,ops,flash,pool,{0,1},256,get("freqs"),get("freqs"));
   backend.set_low_ratio_stream_policy(streams ? DeepseekV41LowRatioStreamPolicy{64,64} : DeepseekV41LowRatioStreamPolicy{});
   auto check=[&](const at::Tensor& value,const std::string& name){if(index_deviation(value,name))return;if(!at::equal(value.cpu().contiguous().view(at::kByte),f.view(name).contiguous().view(at::kByte)))throw std::runtime_error(std::string(streams?"side-stream ":"")+"backend mismatch "+name);++(streams?stream_checks:checks);};
   ForwardContextScope context({backend});ForwardBatch batch;
   auto table=get("table"),mapping=get("mapping");
   for(int step=0;step<4;++step) {
    const auto p=std::to_string(step)+".";const auto ratio=options.compress_ratios[0];
    auto prepared=std::make_shared<DSV4LowRatioMetadata>(backend.prepare(get(p+"pos"),get(p+"slots"),get(p+"raw"),table,mapping,vec(p+"seq"),vec(p+"extend"),step>=2));
    auto& meta=*prepared;backend.forward_metadata=prepared;
    batch.forward_mode=step>=2?ForwardMode::DECODE:ForwardMode::EXTEND;
    if(step>=2)check(meta.swa_indices,p+"swa_indices");
    std::optional<ModelCaptureMode> capture;if(streams && step>=2)capture.emplace();
    auto output=backend.forward_low_ratio_layer(0,get(p+"x"),batch);
    capture.reset();
    check(pool.indexer_buffer(0).narrow(0,1,16),p+"index");
    check(pool.compressed_buffer(0).narrow(0,1,8),p+"cache");
    check(meta.selected[ratio],p+"selected");if(step<2)check(meta.raw_selected[ratio],p+"raw_selected");
    check(output,p+"output");
    if(ratio==2)check(pool.pair_state(0),p+"state");
   }
  }
  std::cout<<"RECORDED DEVIATION fp8_low_ratio_index_cache: "<<index_deviations<<" *.index page checks skipped (native FP8 keys + fp32 scale, upstream FP4)\n";
  std::cout<<checks<<" byte-exact upstream connected attention outputs, "<<stream_checks<<" with side-stream decode\n";
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
