#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: dsa_trtllm_replay MANIFEST DEVICE FIXTURE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, device.index()));
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(argv[1]),
        std::filesystem::path(argv[1]).parent_path());
    PackageKernels kernels(package, device.index());
    TorchCheckpoint fixture(argv[3]);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto prefix = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(prefix + name, device); };
      const auto cpu = [&](const std::string& name) {
        auto t = fixture.load(prefix + name, at::kCPU).contiguous();
        return std::vector<std::int64_t>(t.const_data_ptr<std::int64_t>(),
            t.const_data_ptr<std::int64_t>() + t.numel());
      };
      const auto m = cpu("meta"), lens = cpu("seq_lens"), rows = cpu("req_rows"), qlens = cpu("qlens");
      auto q = get("query"), key = get("key"), initial = get("cache");
      DsaKvPoolDescriptor d;
      d.size=m[0]; d.page_size=m[2]; d.kv_lora_rank=q.size(-1); d.index_head_dim=128;
      d.index_kpool=4; d.index_kpool_compress=true; d.max_running_requests=3;
      d.layer_ids={7}; d.dtype=initial.scalar_type();
      DSATokenToKVPool pool(d,device);
      auto cache=pool.get_key_buffer(7);
      cache.copy_(initial);
      RequestToTokenPool requests(3,m[1],device);
      requests.req_to_token().copy_(get("table"));
      ForwardBatch b;
      b.forward_mode=m[6]?ForwardMode::EXTEND:ForwardMode::DECODE;
      b.batch_size=lens.size(); b.seq_lens_cpu=lens; b.req_pool_indices_cpu=rows;
      b.seq_lens=get("seq_lens"); b.req_pool_indices=get("req_rows"); b.out_cache_loc=get("locations");
      for(auto n:lens) b.seq_lens_sum+=n;
      if(m[6]) {
        b.extend_seq_lens_cpu=std::vector<std::int32_t>(qlens.begin(),qlens.end());
        b.extend_seq_lens=get("qlens"); b.extend_num_tokens=q.size(0);
      }
      DsaAttentionOptions options;
      options.index_topk=m[4]; options.local_heads=m[3]; options.supports_mha_one_shot=false;
      options.sparse_backend="trtllm"; options.workspace_bytes=m[5]; options.max_queries=q.size(0);
      DsaAttentionBackend backend(pool,requests,kernels,{},options);
      RadixAttention layer(m[3],d.kv_lora_rank,std::pow(128.,-.5),1,7,d.kv_lora_rank);
      DsaAttentionForwardArgs args; args.topk_indices=get("topk");
      backend.init_forward_metadata(b);
      auto* metadata=dynamic_cast<DsaAttentionMetadata*>(backend.forward_metadata.get());
      if(!metadata || !at::equal(metadata->cache_seqlens_int32,get("lengths")) ||
          !at::equal(metadata->expanded_seq_lens,get("expanded")))
        throw std::runtime_error("DSA TRT-LLM metadata mismatch: "+prefix);
      const auto check=[&](const at::Tensor& output,const std::string& suffix) {
        for(const auto& pair:{std::pair{output,"output"},{cache,"cache_out"}}) {
          const auto expected=get(std::string(pair.second)+suffix);
          if(pair.first.sizes()!=expected.sizes() || pair.first.scalar_type()!=expected.scalar_type() ||
              !at::equal(pair.first.contiguous().view(at::kByte),expected.contiguous().view(at::kByte)))
            throw std::runtime_error("DSA TRT-LLM "+prefix+pair.second+suffix+" differs from upstream");
        }
      };
      const auto forward=[&]{return backend.forward(q,key,key,layer,b,true,&args);};
      check(forward(),"");
      cache.copy_(initial);
      if(!m[6]) {
        backend.init_cuda_graph_state(lens.size(),q.size(0));
        backend.init_forward_metadata_out_graph(b,true);
      }
      auto* stable=backend.forward_metadata.get();
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); auto output=forward(); graph.capture_end();
      for(const auto& suffix:{std::string("2"),std::string("")}) {
        q.copy_(get("query"+suffix)); key.copy_(get("key"+suffix));
        cache.copy_(get("cache"+suffix)); args.topk_indices.copy_(get("topk"+suffix));
        if(!m[6]) {
          b.can_run_decode_cuda_graph=true;
          backend.init_forward_metadata_out_graph(b);
          if(backend.forward_metadata.get()!=stable)
            throw std::runtime_error("DSA TRT-LLM replay replaced metadata");
        }
        graph.replay(); check(output,suffix);
      }
      std::cout<<"PASS "<<prefix<<"NoPE casts/cache/backend eager/changed/restored graph\n"<<std::flush;
    }
    if(!cases) throw std::runtime_error("empty DSA TRT-LLM fixture");
    std::cout<<"PASS "<<cases<<" DSA TRT-LLM backend cases\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
