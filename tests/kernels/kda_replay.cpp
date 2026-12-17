#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/attention/gdn_convolution.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_loader/safetensors.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string_view>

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
std::vector<std::int64_t> ints(const json::Value& v) {
  std::vector<std::int64_t> r; for(const auto& x:v.array()) r.push_back(x.integer()); return r;
}
void exact(const at::Tensor& a,const at::Tensor& b,const std::string& what) {
  if(!at::equal(a,b)) {
    auto diff=(a.to(at::kFloat)-b.to(at::kFloat)).abs();
    throw std::runtime_error(what+" mismatch: max="+std::to_string(diff.max().item<double>())+
        " count="+std::to_string((a!=b).sum().item<std::int64_t>()));
  }
}
}
int main(int argc,char** argv) {
  try {
    const bool package_tuning=argc==5 && std::string(argv[4])=="--package-tuning";
    if(argc!=4 && !package_tuning) throw std::invalid_argument("usage: kda_replay MANIFEST DEVICE FIXTURE_DIRECTORY [--package-tuning]");
    const at::Device device(at::kCUDA,std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    const auto& kernels=qwen_package_kernels(device.index(),argv[1]);
    const std::string root=argv[3];
    std::ifstream in(root+"/cases.json");
    auto cases=json::parse(std::string(std::istreambuf_iterator<char>(in),{}));
    SafetensorsFile f(root+"/fixture.safetensors");
    std::int64_t index=0;
    for(const auto& row:cases.array()) {
      auto prefix="case"+std::to_string(index++)+".";
      const auto& info=row.object();
      auto lengths=ints(info.at("lengths")), prefixes=ints(info.at("prefixes"));
      // Retained references have N+5 rows. Tracking every live decode row
      // needs distinct destinations through 2*N, including large batches.
      const auto pool_capacity=std::max<std::int64_t>(lengths.size()+4,2*lengths.size());
      auto get=[&](const char* name){
        auto value=load(f,prefix+name,device);
        const std::string_view key=name;
        if(key=="conv" || key=="initial_state" || key=="state" || key=="conv_after" ||
            key=="dec_state" || key=="packed_state" || key=="dec_conv") {
          auto shape=value.sizes().vec();shape[0]=pool_capacity+1;
          auto expanded=at::zeros(shape,value.options());
          expanded.narrow(0,0,value.size(0)).copy_(value);
          return expanded;
        }
        return value;
      };
      const auto H=info.at("heads").integer(), K=info.at("key").integer(), V=info.at("value").integer();
      std::optional<double> lower;
      if(!info.at("lower").is_null()) lower=info.at("lower").number();
      AutotuneTable tuning(package_tuning?kernels.data("tuning"):
          json::Value(json::Value::Object{{"triton",info.at("tuning")}}));
      KDAKernelDispatcher dispatcher(kernels);
      KDAAttnBackend backend(kernels,tuning);
      const auto conv_len=f.tensor(prefix+"conv").shape[1];
      KDAStateDescriptor desc{H*(2*K+V),conv_len,H,V,K};
      MambaStatePool pool(pool_capacity,device);
      pool.reserve_kda_layers(1,desc); pool.register_kda_layer(desc);
      auto conv=pool.kda_convolution_state(0), state=pool.kda_temporal_state(0);
      auto initial=get("initial_state"), before=get("conv"), slots=get("indices");
      auto al=get("a_log"), dt=get("dt_bias"), weight=get("weight");
      auto input=get("qkv"), a=get("a"), b=get("b");
      auto batch=GatedDeltaBatch::extend(lengths,prefixes,slots);
      auto radix=RadixAttention(H,K,1,H,0,V);
      ForwardBatch fb;
      KDAForwardArgs args(weight,al,dt,a,b,pool,0,batch,lower);
      const auto reset=[&]{conv.copy_(before);state.copy_(initial);};
      reset();
      auto output=backend.forward_extend(input,{},{},radix,fb,true,&args);
      exact(output,get("output"),prefix+"extend output");
      exact(state,get("state"),prefix+"extend state");
      exact(conv,get("conv_after"),prefix+"extend conv");

      if (info.contains("physical_padding") && info.at("physical_padding").integer() > 0) {
        const auto padding = info.at("physical_padding").integer();
        auto padded_input = at::cat({input, at::full({padding,input.size(1)}, NAN,input.options())});
        auto padded_a = at::cat({a.reshape({input.size(0),-1}),
            at::full({padding,H*K},NAN,a.options())});
        auto padded_b = at::cat({b.reshape({input.size(0),-1}),
            at::full({padding,H},NAN,b.options())});
        KDAForwardArgs pa(weight,al,dt,padded_a,padded_b,pool,0,batch,lower);
        const auto run = [&] { return backend.forward_extend(padded_input,{},{},radix,fb,true,&pa); };
        const auto check_padding = [&](const at::Tensor& result) {
          exact(result,get("padded_output"),prefix+"T physical padding output");
          exact(state,get("state"),prefix+"padded extend state");
          exact(conv,get("conv_after"),prefix+"padded extend conv");
        };
        reset();check_padding(run());
        c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
        auto stream=c10::cuda::getStreamFromPool(false,device.index());
        c10::cuda::CUDAStreamGuard scope(stream);
        reset();stream.synchronize();at::cuda::CUDAGraph graph;
        graph.capture_begin();auto captured=run();graph.capture_end();
        for (float fill : {0.0f, 123.0f}) {
          padded_input.narrow(0,input.size(0),padding).fill_(fill);
          padded_a.narrow(0,input.size(0),padding).fill_(fill);
          padded_b.narrow(0,input.size(0),padding).fill_(fill);
          reset();graph.replay();stream.synchronize();check_padding(captured);
        }
      }

      // Direct dispatcher checks FP32 prefix snapshots before any BF16 cast.
      const auto T=input.size(0);
      reset();
      auto cx=input.transpose(0,1), co=at::empty_like(cx);
      gdn_convolution_extend(kernels,weight,conv.transpose(-1,-2),cx,co,batch);
      auto cqkv=co.transpose(0,1);
      auto q=cqkv.narrow(1,0,H*K).reshape({1,T,H,K});
      auto k=cqkv.narrow(1,H*K,H*K).reshape({1,T,H,K});
      auto v=cqkv.narrow(1,2*H*K,H*V).reshape({1,T,H,V});
      state.copy_(initial);
      auto track=at::zeros_like(get("track"));
      auto result=dispatcher.extend(tuning,q,k,v,a,b,al,dt,state,batch,lower,track,get("track_idx"));
      exact(result.output,get("output"),prefix+"dispatcher output");
      exact(result.chunk_states,get("chunks"),prefix+"BF16 chunk states");
      exact(track,get("track"),prefix+"FP32 tracked states");
      exact(state,get("state"),prefix+"dispatcher final state");

      // The hybrid prefix-cache path keeps raw convolution history and the
      // full-precision recurrent snapshot together in a distinct track slot.
      std::vector<std::int64_t> track_seq,track_dst;
      std::vector<std::int32_t> track_slots,working_slots;
      for(std::size_t i=0;i<lengths.size();++i) {
        track_seq.push_back(lengths[i]>=64?prefixes[i]+lengths[i]:-1);
        track_dst.push_back(lengths.size()+i+1);
        track_slots.push_back(track_dst.back());working_slots.push_back(i+1);
      }
      auto tracked_batch=batch;
      tracked_batch.set_extend_tracking(lengths,prefixes,track_seq,track_slots,working_slots,conv_len);
      auto tracking=make_kda_track_metadata(lengths,prefixes,track_seq,track_dst,device);
      KDAForwardArgs ta(weight,al,dt,a,b,pool,0,tracked_batch,lower,&tracking);
      auto expected_state=get("state"),expected_conv=get("conv_after");
      for(std::size_t i=0;i<lengths.size();++i) if(track_seq[i]>=0) {
        expected_state[track_dst[i]].copy_(lengths[i]%64?get("track")[i]:expected_state[i+1]);
      }
      if(tracked_batch.track_conv_indices.defined())
        expected_conv.index_copy_(0,tracked_batch.track_conv_dst,
            input.index_select(0,tracked_batch.track_conv_indices.flatten())
                .view({tracked_batch.track_conv_indices.size(0),conv_len,H*(2*K+V)}));
      reset();
      exact(backend.forward_extend(input,{},{},radix,fb,true,&ta),get("output"),prefix+"tracked extend output");
      exact(state,expected_state,prefix+"prefix-cache temporal snapshot");
      exact(conv,expected_conv,prefix+"prefix-cache convolution snapshot");
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      {
        auto s=c10::cuda::getStreamFromPool(false,device.index());
        c10::cuda::CUDAStreamGuard scope(s);at::cuda::CUDAGraph graph;
        graph.capture_begin();reset();
        auto out=backend.forward_extend(input,{},{},radix,fb,true,&ta);
        graph.capture_end();graph.replay();s.synchronize();
        exact(out,get("output"),prefix+"prefill graph output");
        exact(state,expected_state,prefix+"prefill graph tracked state");
        exact(conv,expected_conv,prefix+"prefill graph tracked convolution");
      }

      auto dec_input=get("dec_qkv"), dec_a=get("dec_a"), dec_b=get("dec_b");
      auto dec_indices=get("dec_indices");
      auto decode_batch=GatedDeltaBatch::decode_step(dec_indices);
      decode_batch.query_start_loc=get("dec_cu");
      KDAForwardArgs da(weight,al,dt,dec_a,dec_b,pool,0,decode_batch,lower);
      auto prefill_state=get("state"), prefill_conv=get("conv_after");
      const auto decode_reset=[&]{state.copy_(prefill_state);conv.copy_(prefill_conv);};
      const auto check_decode=[&](const at::Tensor& out){
        // The conv kernel skips -1 rows without initializing their output.
        // These discarded graph-padding rows have no numerical contract.
        exact(out.narrow(1,0,lengths.size()),
            get(lower?"decode":"packed").narrow(1,0,lengths.size()),prefix+"decode output");
        exact(state,get(lower?"dec_state":"packed_state"),prefix+"decode state");
        exact(conv,get("dec_conv"),prefix+"decode convolution");
      };
      decode_reset();
      check_decode(backend.forward_decode(dec_input,{},{},radix,fb,true,&da));
      // The same decode fixture must survive DP's physical EXTEND
      // label, including recurrent writes and captured replay through the
      // wrapper.
      HybridLinearAttnBackend hybrid(std::make_unique<AttentionBackend>(),
          std::make_unique<KDAAttnBackend>(kernels,tuning), {1});
      fb.forward_mode=ForwardMode::EXTEND;
      fb.original_forward_mode=ForwardMode::DECODE;
      decode_reset();
      check_decode(hybrid.forward(dec_input,{},{},radix,fb,true,&da));
      // Warm all launch specializations before capture. State indices and
      // gate values remain device inputs, rather than capture-time constants.
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      auto capture_stream=c10::cuda::getStreamFromPool(false,device.index());
      c10::cuda::CUDAStreamGuard sg(capture_stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      decode_reset();
      auto captured=hybrid.forward(dec_input,{},{},radix,fb,true,&da);
      graph.capture_end(); graph.replay(); capture_stream.synchronize();
      check_decode(captured);
      if(lengths.size()>1) {
        dec_indices.narrow(0,0,lengths.size()).copy_(dec_indices.narrow(0,0,lengths.size()).flip({0}));
        decode_reset();auto eager=backend.forward_decode(dec_input,{},{},radix,fb,true,&da);
        auto es=state.clone(),ec=conv.clone();
        graph.replay();capture_stream.synchronize();
        exact(captured.narrow(1,0,lengths.size()),eager.narrow(1,0,lengths.size()),prefix+"dynamic graph indices output");
        exact(state,es,prefix+"dynamic graph indices state");
        exact(conv,ec,prefix+"dynamic graph indices convolution");
      }
      // Decode snapshots follow the live GPU mask, across graph replays.
      dec_indices.copy_(get("dec_indices"));
      fb.mamba_track_mask=at::zeros({dec_indices.numel()},dec_indices.options().dtype(at::kBool));
      fb.mamba_track_indices=at::zeros({dec_indices.numel()},dec_indices.options().dtype(at::kLong));
      decode_reset();
      backend.forward_decode(dec_input,{},{},radix,fb,true,&da);
      capture_stream.synchronize();
      at::cuda::CUDAGraph tracked_graph;
      tracked_graph.capture_begin();decode_reset();
      auto tracked_out=backend.forward_decode(dec_input,{},{},radix,fb,true,&da);
      tracked_graph.capture_end();
      for(int active=0;active<2;++active) {
        fb.mamba_track_mask.zero_();
        auto tracked_state=get(lower?"dec_state":"packed_state"), tracked_conv=get("dec_conv");
        if(active) for(std::size_t row=0;row<lengths.size();++row) {
          const auto destination=lengths.size()+row+1;
          fb.mamba_track_mask[row].fill_(true);
          fb.mamba_track_indices[row].fill_(destination);
          tracked_state[destination].copy_(tracked_state[row+1]);
          tracked_conv[destination].copy_(tracked_conv[row+1]);
        }
        tracked_graph.replay();capture_stream.synchronize();
        exact(tracked_out.narrow(1,0,lengths.size()),
            get(lower?"decode":"packed").narrow(1,0,lengths.size()),prefix+"tracked decode output");
        exact(state,tracked_state,prefix+"tracked decode temporal");
        exact(conv,tracked_conv,prefix+"tracked decode convolution");
      }
      fb.mamba_track_mask=at::Tensor();fb.mamba_track_indices=at::Tensor();
      // Persistent state copy/branch/release/reuse uses the same pool API as
      // FULL+MAMBA; neither component may alias the branch's live state.
      auto owner=pool.adopt(1);
      auto branch=pool.fork(owner);
      if(!branch) throw std::runtime_error("cannot fork KDA state");
      auto saved=state[1].clone(), saved_conv=conv[1].clone();
      state[1].zero_();conv[1].zero_();
      exact(state[branch->slot],saved,prefix+"fork temporal");
      exact(conv[branch->slot],saved_conv,prefix+"fork convolution");
      pool.release(*branch);
      auto reused=pool.allocate();
      if(!reused || reused->slot!=branch->slot || pool.active(*branch)) throw std::runtime_error("KDA generation reuse mismatch");
      exact(state[reused->slot],at::zeros_like(saved),prefix+"reuse clears temporal");
      exact(conv[reused->slot],at::zeros_like(saved_conv),prefix+"reuse clears convolution");
      pool.reset_padding_slot();
      exact(state[0],at::zeros_like(saved),prefix+"padding reset");
      std::cout<<prefix<<" extend/decode/state/snapshot/graph/branch/reuse exact\n";
    }
    if(index==0) throw std::runtime_error("empty KDA fixture");
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
