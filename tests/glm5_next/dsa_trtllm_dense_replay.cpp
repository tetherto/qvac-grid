#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
int main(int argc, char** argv) {
  try {
    if (argc != 4) throw std::invalid_argument("usage: dsa_trtllm_dense_replay MANIFEST DEVICE FIXTURE");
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
        return std::vector<std::int64_t>(t.const_data_ptr<std::int64_t>(), t.const_data_ptr<std::int64_t>() + t.numel());
      };
      const auto m=cpu("meta"), lens=cpu("seq_lens"), qlens=cpu("qlens");
      auto q=get("query"), packed=at::cat({get("key"),get("value")},-1);
      const auto dim=q.size(-1), heads=q.size(1);
      auto k=packed.narrow(-1,0,dim), v=packed.narrow(-1,dim,dim);
      DsaKvPoolDescriptor d;
      d.size=4096; d.page_size=256; d.kv_lora_rank=512; d.index_head_dim=128;
      d.index_kpool=4; d.index_kpool_compress=true; d.max_running_requests=lens.size(); d.layer_ids={7};
      d.dtype=m[1]?at::kFloat8_e4m3fn:at::kBFloat16;
      DSATokenToKVPool pool(d,device);
      RequestToTokenPool requests(lens.size(),1024,device);
      for(std::int64_t i=1;i<=static_cast<std::int64_t>(lens.size());++i)
        requests.req_to_token()[i].copy_(at::arange(1024,requests.req_to_token().options())+(i-1)*1024+256);
      ForwardBatch b;
      b.forward_mode=ForwardMode::EXTEND; b.batch_size=lens.size(); b.seq_lens_cpu=lens;
      for(std::int64_t i=1;i<=b.batch_size;++i) b.req_pool_indices_cpu.push_back(i);
      b.seq_lens=get("seq_lens");
      b.req_pool_indices=at::arange(1,b.batch_size+1,b.seq_lens.options());
      for(auto n:lens) b.seq_lens_sum+=n;
      b.extend_seq_lens_cpu=std::vector<std::int32_t>(qlens.begin(),qlens.end());
      b.extend_seq_lens=get("qlens"); b.extend_num_tokens=q.size(0);
      DsaAttentionOptions options;
      options.index_topk=2048; options.local_heads=heads; options.sparse_backend="trtllm";
      options.dense_backend="trtllm"; options.workspace_bytes=m[0]; options.max_queries=q.size(0);
      DsaAttentionBackend backend(pool,requests,kernels,{},options);
      RadixAttention layer(heads,dim,1./16,heads,7,dim);
      backend.init_forward_metadata(b);
      auto* metadata=dynamic_cast<DsaAttentionMetadata*>(backend.forward_metadata.get());
      if(!metadata || !metadata->use_mha ||
          !at::equal(metadata->dense_cu_seqlens_q,get("cu_q")) ||
          !at::equal(metadata->dense_cu_seqlens_k,get("cu_k")))
        throw std::runtime_error("DSA dense metadata mismatch: "+prefix);
      if (metadata->mha_one_shot_kv_indices.defined() != (b.seq_lens_sum > b.extend_num_tokens))
        throw std::runtime_error("DSA dense must reread cached KV only for prefixed batches: "+prefix);
      const auto check=[&](const at::Tensor& output,const std::string& suffix) {
        const auto expected=get("output"+suffix);
        if(output.sizes()!=expected.sizes() || output.scalar_type()!=expected.scalar_type() ||
            !at::equal(output.contiguous().view(at::kByte),expected.contiguous().view(at::kByte)))
          throw std::runtime_error("DSA TRT-LLM dense "+prefix+suffix+" differs from upstream");
      };
      const auto forward=[&]{return backend.forward(q,k,v,layer,b,false,nullptr);};
      check(forward(),"");
      at::cuda::CUDAGraph graph;
      graph.capture_begin(); auto output=forward(); graph.capture_end();
      for(const auto& suffix:{std::string("2"),std::string("")}) {
        q.copy_(get("query"+suffix)); k.copy_(get("key"+suffix)); v.copy_(get("value"+suffix));
        graph.replay(); check(output,suffix);
      }
      std::cout<<"PASS "<<prefix<<"dense MHA metadata/strided KV eager/changed/restored graph\n"<<std::flush;
    }
    if(!cases) throw std::runtime_error("empty DSA TRT-LLM dense fixture");
    std::cout<<"PASS "<<cases<<" DSA TRT-LLM dense cases\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
