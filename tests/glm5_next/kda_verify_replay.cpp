#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/kda_cutedsl_verify.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

using namespace qvac_grid;
namespace {
at::Tensor load(const SafetensorsFile& f,const std::string& name,const at::Device& device) {
  const auto& t=f.tensor(name);
  auto dtype=t.dtype=="BF16"?at::kBFloat16:t.dtype=="F32"?at::kFloat:t.dtype=="I32"?at::kInt:at::kLong;
  auto host=at::empty(t.shape,at::TensorOptions().dtype(dtype));
  auto bytes=f.data(name);
  if(bytes.size()!=static_cast<std::size_t>(host.nbytes())) throw std::runtime_error("fixture size mismatch");
  std::memcpy(host.data_ptr(),bytes.data(),bytes.size()); return host.to(device);
}
void exact(const at::Tensor& a,const at::Tensor& b,const std::string& what) {
  if(!at::equal(a,b)) {
    auto diff=(a.to(at::kFloat)-b.to(at::kFloat)).abs();
    throw std::runtime_error(what+" max="+std::to_string(diff.max().item<double>())+
        " count="+std::to_string((a!=b).sum().item<std::int64_t>()));
  }
}
}
int main(int argc,char** argv) {
  try {
    // --nv-cutedsl: the SM10x fused CuTe verify fixture, recorded with SGLang's
    // CuTe DSL verify path live, against the nv_cutedsl verify backend.
    const bool replay=argc==3 && std::string(argv[2])=="--replayssm";
    const bool nv=argc==3 && std::string(argv[2])=="--nv-cutedsl";
    const char* variable=nv?"QVAC_GRID_TEST_KDA_NV_CUTEDSL_VERIFY_FIXTURE":"QVAC_GRID_TEST_KDA_VERIFY_FIXTURE";
    const auto* fixture=std::getenv(variable);
    if(!fixture) {std::cout<<"QVAC_GRID_TEST_SKIPPED: set "<<variable<<"\n";return 0;}
    const char* manifest=(nv || replay)?std::getenv("QVAC_GRID_TEST_DSA_MANIFEST"):(argc==3?argv[1]:nullptr);
    if(!manifest) {std::cout<<"QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_DSA_MANIFEST\n";return 0;}
    if(argc!=3) throw std::invalid_argument("usage: kda_verify_replay MANIFEST DEVICE | DEVICE --nv-cutedsl");
    const at::Device device(at::kCUDA,std::stoi(argv[(nv || replay)?1:2]));c10::cuda::CUDAGuard guard(device);
    int major=0;
    if(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,device.index())!=cudaSuccess)
      throw std::runtime_error("cannot query the CUDA device");
    if(nv && major!=10) {std::cout<<"QVAC_GRID_TEST_SKIPPED: nv_cutedsl verify requires SM10x\n";return 0;}
    const auto& kernels=qwen_package_kernels(device.index(),manifest);
    const std::string root=fixture;
    std::ifstream in(root+"/cases.json");
    auto cases=json::parse(std::string(std::istreambuf_iterator<char>(in),{}));
    std::size_t index=0;
    for(const auto& row:cases.array()) {
      auto label="case"+std::to_string(index++);
      const auto& info=row.object();
      auto n=info.at("n").integer(), steps=info.at("steps").integer(), width=info.at("width").integer();
      auto H=info.at("heads").integer(), K=info.at("key").integer(), V=info.at("value").integer();
      auto layers=info.at("layers").integer();const bool tree=info.at("tree").boolean();
      if (replay && tree) continue;
      std::optional<double> lower;if(!info.at("lower").is_null()) lower=info.at("lower").number();
      SafetensorsFile f(root+"/"+label+".safetensors");
      auto get=[&](int variant,const char* name){return load(f,"v"+std::to_string(variant)+"."+name,device);};
      AutotuneTable tuning(json::parse("{}"));
      KDAAttnBackend backend(kernels,tuning,{"triton","triton",nv?"nv_cutedsl":"triton"});
      MambaStatePool pool(2*n+2,device);KDAStateDescriptor d{H*(2*K+V),width-1,H,V,K};
      pool.reserve_kda_layers(layers,d);
      for(int l=0;l<layers;++l) pool.register_kda_layer(d);
      pool.reserve_speculative(n+1,steps,tree?2:1,!replay);
      if (replay) {
        std::int64_t len = 16;
        while (len < steps) len *= 2;
        pool.reserve_replayssm_spec(n+1,len,H,steps);
        prepare_commit_verify_states(kernels,pool,n+1);
      }
      auto state=pool.packed_gdn_temporal(), conv=pool.packed_gdn_convolution();
      auto scratch=pool.packed_gdn_intermediate_temporal();
      auto windows=pool.packed_gdn_intermediate_convolution_windows();
      auto input=get(0,"qkv"),a=get(0,"a"),b=get(0,"b"),al=get(0,"al"),dt=get(0,"dt"),weights=get(0,"weights");
      auto indices=get(0,"ids"),inter_ids=get(0,"inter_ids");
      auto batch=GatedDeltaBatch::target_verify_step(indices,steps,inter_ids,n);
      if(tree) {
        batch.retrieve_next_token=get(0,"next_token");batch.retrieve_next_sibling=get(0,"sibling");
        batch.retrieve_parent_token=at::full({n+1,steps},-1,indices.options());
      }
      ForwardBatch fb;RadixAttention radix(H,K,1,H,0);
      const auto prepare=[&](int variant) {
        input.copy_(get(variant,"qkv"));a.copy_(get(variant,"a"));b.copy_(get(variant,"b"));
        al.copy_(get(variant,"al"));dt.copy_(get(variant,"dt"));weights.copy_(get(variant,"weights"));
        indices.copy_(get(variant,"ids"));batch.query_start_loc.copy_(get(variant,"cu"));
        state.copy_(get(variant,"initial_state"));conv.copy_(get(variant,"initial_conv"));
        if (!replay) scratch.fill_(-7);
        windows.fill_(-9);
        if(tree) batch.retrieve_parent_token.fill_(-1);
      };
      if(nv) {
        KDACuteDslVerifyInputs fused{input[0],a[0],b[0],weights[0],pool.kda_convolution_state(0),
            pool.kda_temporal_state(0),pool.gdn_intermediate_temporal(0),
            pool.gdn_intermediate_convolution_windows(0),steps,false,false,lower};
        if(!kda_nv_cutedsl_verify_supported(major,fused))
          throw std::runtime_error(label+" fixture is outside the nv_cutedsl contract");
      }
      const auto forward=[&](std::int64_t padding=0) {
        std::vector<at::Tensor> outputs;
        for(int l=0;l<layers;++l) {
          auto w=weights[l], log=al[l], bias=dt[l], gate=a[l], beta=b[l];
          auto qkv=input[l];
          if (padding) {
            // Extra MLP rows need not be a whole speculative sequence.
            qkv=at::cat({qkv,at::full({padding,qkv.size(1)},123,qkv.options())});
            gate=at::cat({gate.reshape({batch.num_tokens,-1}),
                at::full({padding,H*K},123,gate.options())});
            beta=at::cat({beta.reshape({batch.num_tokens,-1}),
                at::full({padding,H},123,beta.options())});
          }
          KDAForwardArgs args(w,log,bias,gate,beta,pool,l,batch,lower);
          auto output=backend.forward_extend(qkv,{},{},radix,fb,true,&args);
          outputs.push_back(output);
        }
        return at::stack(outputs);
      };
      const auto check=[&](const at::Tensor& output,int variant) {
        exact(output.narrow(2,0,n*steps),get(variant,"output"),label+" verify output");
        if (output.size(2)>batch.num_tokens) {
          auto tail=output.slice(2,batch.num_tokens);
          exact(tail,at::zeros_like(tail),label+" verify physical padding");
        }
        exact(state,get(variant,"after_state"),label+" verify persistent recurrence");
        exact(conv,get(variant,"after_conv"),label+" verify persistent convolution");
        if (!replay) exact(scratch,get(variant,"scratch"),label+" FP32 intermediate states");
        exact(windows,get(variant,"windows"),label+" intermediate convolution windows");
        if(tree) exact(batch.retrieve_parent_token,get(variant,"parent"),label+" tree parents");
        VerifyCommitSteps commit{get(variant,"last"),get(variant,"track")};
        commit_verify_states(kernels,pool,indices,commit,get(variant,"dst"));
        exact(state,get(variant,"state"),label+" partial-rejection commit/track recurrence");
        exact(conv,get(variant,"conv"),label+" partial-rejection commit/track convolution");
      };
      prepare(0);check(forward(),0);
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      auto stream=c10::cuda::getStreamFromPool(false,device.index());c10::cuda::CUDAStreamGuard scope(stream);
      prepare(0);stream.synchronize();at::cuda::CUDAGraph graph;
      graph.capture_begin();auto captured=forward();graph.capture_end();
      for(int variant=0;variant<info.at("variants").integer();++variant) {
        prepare(variant);graph.replay();stream.synchronize();check(captured,variant);
      }
      prepare(0);check(forward(1),0);
      prepare(0);stream.synchronize();at::cuda::CUDAGraph padded_graph;
      padded_graph.capture_begin();auto padded=forward(steps+1);padded_graph.capture_end();
      for(int variant=0;variant<info.at("variants").integer();++variant) {
        prepare(variant);padded_graph.replay();stream.synchronize();check(padded,variant);
      }
      // Acceptance must stay asynchronous: descriptor staging belongs to pool
      // reservation, so the actual production scatter is capture-safe too.
      VerifyCommitSteps commit{get(0,"last"),get(0,"track")};
      auto destinations=get(0,"dst");
      prepare(0);graph.replay();stream.synchronize();
      at::cuda::CUDAGraph commit_graph;
      commit_graph.capture_begin();
      commit_verify_states(kernels,pool,indices,commit,destinations);
      commit_graph.capture_end();
      for(int variant=0;variant<info.at("variants").integer();++variant) {
        prepare(variant);graph.replay();
        commit.last_correct.copy_(get(variant,"last"));commit.track.copy_(get(variant,"track"));
        destinations.copy_(get(variant,"dst"));commit_graph.replay();stream.synchronize();
        exact(state,get(variant,"state"),label+" captured acceptance recurrence");
        exact(conv,get(variant,"conv"),label+" captured acceptance convolution");
      }
      stream.synchronize();
      std::cout<<label<<" verify/commit/track and changed-input/slot graph replay exact\n";
    }
    if(index!=(nv?cases.array().size():30))
      throw std::runtime_error("unexpected pinned KDA verify fixture count");
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
