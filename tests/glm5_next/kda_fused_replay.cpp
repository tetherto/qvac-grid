#include "qvac_grid/layers/attention/kda_fused_decode.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>
#include <cstdlib>
#include <iostream>
using namespace qvac_grid;
int main(int argc,char** argv) {
  if(argc!=3) return 2;
  try {
    c10::cuda::CUDAGuard guard(0);
    auto& kernels=qwen_package_kernels(0,argv[1]);
    const SafetensorsFile file(argv[2]);
    const auto get=[&](const std::string& name) {
      const auto& info=file.tensor(name);
      const auto dtype=info.dtype=="BF16"?at::kBFloat16:info.dtype=="F32"?at::kFloat:at::kInt;
      auto host=at::empty(info.shape,at::TensorOptions().dtype(dtype));
      const auto bytes=file.data(name);
      if(bytes.size()!=std::size_t(host.nbytes())) throw std::runtime_error("fixture bytes mismatch");
      std::memcpy(host.data_ptr(),bytes.data(),bytes.size()); return host.to(at::Device(at::kCUDA,0));
    };
    auto qkv=get("v0.qkv"), a=get("v0.a"), b=get("v0.b"), gate=get("v0.gate"), indices=get("v0.indices");
    const auto initial_state=get("v0.state"), initial_conv=get("v0.conv");
    // Same-lifetime multi-layer envelopes must retain their non-dense slot pitch.
    auto state_storage=at::zeros({initial_state.size(0),2,initial_state.size(1),128,128},initial_state.options());
    auto state=state_storage.select(1,1);
    auto conv_storage=at::zeros({initial_conv.size(0),2,3,initial_conv.size(2)},initial_conv.options());
    auto conv=conv_storage.select(1,1);
    auto dt=get("v0.dt");
    KDAFusedDecode fused(kernels,state.size(1),128,4,-5.0);
    const auto prepare=[&](int v) { auto p="v"+std::to_string(v)+"."; fused.prepare(get(p+"weight"),get(p+"al"),get(p+"norm")); dt.copy_(get(p+"dt")); };
    const auto compare=[&](const at::Tensor& actual,const at::Tensor& expected,const char* what) {
      if(!at::equal(actual,expected)) throw std::runtime_error(std::string(what)+" max="+std::to_string((actual.to(at::kFloat)-expected.to(at::kFloat)).abs().max().item<double>()));
    };
    prepare(0); state.copy_(initial_state); conv.copy_(initial_conv);
    if(!fused.covered(qkv,a,b,conv,state,indices,gate)) throw std::runtime_error("T covered shape rejected");
    auto output=fused.forward(qkv,a,b,conv,state,indices,gate,dt,1e-5);
    compare(output,get("v0.output"),"eager output"); compare(state,get("v0.state_after"),"eager state"); compare(conv,get("v0.conv_after"),"eager conv");
    at::cuda::CUDAGraph graph;
    C10_CUDA_CHECK(cudaDeviceSynchronize());
    auto stream=c10::cuda::getStreamFromPool(); c10::cuda::CUDAStreamGuard stream_guard(stream);
    graph.capture_begin(); output=fused.forward(qkv,a,b,conv,state,indices,gate,dt,1e-5); graph.capture_end();
    for(int v=0;v<2;++v) {
      const auto p="v"+std::to_string(v)+".";
      // Reload static weights after capture; a captured graph must see new contents.
      prepare(v); qkv.copy_(get(p+"qkv")); a.copy_(get(p+"a")); b.copy_(get(p+"b")); gate.copy_(get(p+"gate")); indices.copy_(get(p+"indices"));
      state.copy_(get(p+"state")); conv.copy_(get(p+"conv")); graph.replay();
      compare(output,get(p+"output"),"graph output"); compare(state,get(p+"state_after"),"graph state"); compare(conv,get(p+"conv_after"),"graph conv");
    }
    if(fused.covered(qkv,a,b,conv,state,indices.to(at::kLong),gate)) throw std::runtime_error("unsupported index dtype accepted");
    if(qkv.size(0)==1 && kernels.manifest().target()=="sm90") {
      auto oversized=qkv.expand({2048/state.size(1),qkv.size(1)});
      if(fused.covered(oversized,a.expand({oversized.size(0),a.size(1)}),b.expand({oversized.size(0),b.size(1)}),conv,state,indices,gate.expand({oversized.size(0),gate.size(1)}))) throw std::runtime_error("Hopper cutoff accepted");
    }
    std::cout << "9 exact T eager/graph/reload comparisons; coverage rejects pass\n";
  } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
