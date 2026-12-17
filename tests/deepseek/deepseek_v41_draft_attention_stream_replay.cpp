#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <fstream>
#include <sstream>
#include <iostream>
using namespace qvac_grid;
namespace {
json::Value read_json(const std::filesystem::path& path) {
  std::ifstream f(path);std::ostringstream s;s<<f.rdbuf();return json::parse(s.str());
}
}
int main(int argc,char** argv) {
  if(argc!=4)return 77;
  try {
    c10::cuda::CUDAStreamGuard main_guard(c10::cuda::getStreamFromPool());
    auto package=std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[2]),argv[3]);
    DeepseekV41DraftAttentionStreamPolicy policy;
    for(const auto& r:package->manifest().data_files())if(r.name=="dspark_stream_policy") {
      const auto path=package->artifact_path_for_data(r);
      if(sha256_file(path)!=r.sha256)throw std::runtime_error("draft policy hash mismatch");
      std::ifstream f(path);std::ostringstream s;s<<f.rdbuf();
      policy=deepseek_v41_parse_draft_attention_stream_policy(s.str(),package->manifest().upstream_commit(),true);
    }
    if(!policy.enabled())return 77;
    PackageKernels kernels(package,0);DeepseekAotOps ops(*package,0);
    TorchCheckpoint fixture(argv[1]);const auto config=read_json(std::filesystem::path(argv[1])/"config.json");
    const auto tp=config.at("replay_tp").integer();
    DeepseekV41Parameters parameters(config,{0,tp},at::Device(at::kCUDA,0),&kernels,true);
    for(const auto& [name,param]:parameters.bindings().parameters)
      if(fixture.contains(name))param->data.copy_(fixture.view(name));
    for(const auto* name:{"wq_a","wkv","wq_b"})
      parameters.linear(std::string("model.layers.0.self_attn.")+name).process_weights_after_loading();
    const auto get=[&](const std::string& name){return fixture.view(name).cuda();};
    const auto freqs=get("freqs");
    DeepseekV41MqaProjections projections(parameters,config,ops,0,{0,tp},freqs,true);
    const auto layout=DeepseekV4CacheLayout::packaged_defaults();
    auto options=at::TensorOptions().device(at::kCUDA).dtype(at::kByte);
    const auto side=deepseek_v4_alt_stream(0,0);
    int checked=0,overlapped=0,fallback=0;
    const auto cases=read_json(std::filesystem::path(argv[1])/"cases.json");
    for(const auto& value:cases.array()) {
      const auto rows=value.integer();const auto prefix=std::to_string(rows)+".";
      auto x=get(prefix+"0.input"),positions=get(prefix+"0.positions");
      auto locations=at::arange(rows,x.options().dtype(at::kInt));
      auto cache=at::zeros({2,layout.kv_bytes_per_page_padded},options);
      auto expected=at::zeros_like(cache);at::Tensor observed_kv;
      const auto store=[&](const at::Tensor& kv) {
        observed_kv=kv;ops.kv_norm_rope_store(kv,projections.kv_norm_weight(),freqs,
            positions,locations,cache,config.at("rms_norm_eps").number());
      };
      const auto compare=[&](const at::Tensor& a,const at::Tensor& b,const std::string& name) {
        if(!at::equal(a.cpu().contiguous().view(at::kByte),b.cpu().contiguous().view(at::kByte)))
          throw std::runtime_error("draft attention mismatch "+prefix+name);
        ++checked;
      };
      // Warm all unchanged kernels before capture, including the side stream.
      auto result=projections.prepare_split(x,positions,store);
      compare(result.q_lora,fixture.view(prefix+"0.q_lora"),"eager.q_lora");
      compare(result.q,fixture.view(prefix+"0.q"),"eager.q");
      compare(observed_kv,fixture.view(prefix+"0.kv_raw"),"eager.kv");
      const auto stream=policy.allows(rows,true)?std::optional(side):std::nullopt;
      result=projections.prepare_split(x,positions,store,stream);
      (void)result.q.cpu();
      at::cuda::CUDAGraph graph;
      graph.capture_begin();cache.zero_();result=projections.prepare_split(x,positions,store,stream);graph.capture_end();
      for(int iteration=0;iteration<4;++iteration) {
        const auto key=prefix+std::to_string(iteration)+".";
        x.copy_(get(key+"input"));positions.copy_(get(key+"positions"));
        locations.copy_((at::arange(rows,locations.options())*7+iteration*13).remainder(layout.swa_page_size));
        expected.zero_();ops.kv_norm_rope_store(get(key+"kv_raw"),projections.kv_norm_weight(),
            freqs,positions,locations,expected,config.at("rms_norm_eps").number());
        graph.replay();
        compare(result.q_lora,fixture.view(key+"q_lora"),"graph.q_lora");
        compare(result.q,fixture.view(key+"q"),"graph.q");
        compare(observed_kv,fixture.view(key+"kv_raw"),"graph.kv");
        compare(cache,expected,"graph.cache");
      }
      if(stream)++overlapped;else ++fallback;
    }
    if(!checked || !overlapped || !fallback)throw std::runtime_error("incomplete stream/boundary fixture");
    std::cout<<checked<<" exact pinned/changed-input graph checks, "<<overlapped
             <<" eligible row cases and "<<fallback<<" serial boundary cases\n";
  }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
