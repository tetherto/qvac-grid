#include "qvac_grid/utils/word_copy.h"
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/utils/host_tensor.h"
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::int64_t cd(std::int64_t n, std::int64_t d) { return (n+d-1)/d; }
std::int64_t pow2(std::int64_t n) { std::int64_t r=1; while(r<n) r*=2; return r; }
}
KDAPrefillGraphMetadata::KDAPrefillGraphMetadata(std::int64_t tokens, bool tracking,
    const at::Device& device, std::int64_t cap, bool flashinfer)
    : num_tokens(tokens), max_seqs(std::max<std::int64_t>(1,std::min(tokens,cap))),
      max_chunks(cd(tokens,64)+max_seqs), max_conv_blocks(cd(tokens,8)+max_seqs), track(tracking) {
  if(tokens<=0 || cap<=0) throw std::invalid_argument("KDA graph requires positive token/sequence bounds");
  const auto opts=at::TensorOptions().device(device).dtype(at::kInt);
  const std::vector<std::int64_t> sizes{max_seqs+1,2*max_chunks,max_seqs+1,
      2*max_conv_blocks,max_seqs,max_seqs,max_seqs,1};
  packed=at::zeros({std::accumulate(sizes.begin(),sizes.end(),std::int64_t{0})},opts);
  auto views=packed.split_with_sizes(sizes);
  batch.num_sequences=max_seqs; batch.num_tokens=tokens;
  batch.query_start_loc=views[0]; batch.chunk_indices_64=views[1].view({max_chunks,2});
  batch.chunk_offsets_64=views[2]; batch.num_chunks_64=max_chunks;
  conv_block_table=views[3].view({max_conv_blocks,2});
  track_chunk_idx=views[4]; track_mode=views[5]; track_conv_start=views[6]; num_logical_tokens=views[7];
  batch.cache_indices=at::full({max_seqs},-1,opts);
  batch.has_initial_state=at::zeros({max_seqs},opts.dtype(at::kBool));
  track_dst=at::zeros({max_seqs},opts.dtype(at::kLong));
  token_index=at::arange(tokens,opts);
  if(flashinfer) {
    flashinfer_cu_seqlens=at::empty({max_seqs+1},opts.dtype(at::kLong));
    flashinfer_cache_indices=at::empty({max_seqs},opts);
    if(track) {
      checkpoint_cu_starts=at::empty_like(flashinfer_cu_seqlens);
      checkpoint_indices=at::full({tokens/64},-1,opts);
      checkpoint_rows=at::arange(max_seqs,opts.dtype(at::kLong));
    }
  }
  host_.resize(packed.numel());
}
void KDAPrefillGraphMetadata::fill(const std::vector<std::int64_t>& lens,
    const std::vector<std::int64_t>& prefix, const at::Tensor& slots,
    const std::vector<std::int64_t>& track_lens, const std::vector<std::int64_t>& destinations,
    std::int64_t conv_len, std::int64_t cache_chunk) {
  const auto n=static_cast<std::int64_t>(lens.size());
  const auto total=std::accumulate(lens.begin(),lens.end(),std::int64_t{0});
  if(n<=0 || n>max_seqs || total>num_tokens || prefix.size()!=lens.size() || slots.numel()!=n ||
      (!track_lens.empty() && (track_lens.size()!=lens.size() || destinations.size()!=lens.size())) ||
      std::any_of(lens.begin(),lens.end(),[](auto x){return x<=0;}))
    throw std::invalid_argument("KDA batch exceeds graph bounds or has inconsistent metadata");
  std::fill(host_.begin(),host_.end(),0);
  std::vector<std::int32_t> cu(max_seqs+1,total), offsets(max_seqs+1,0);
  cu[0]=0;
  for(std::int64_t i=0;i<n;++i) { cu[i+1]=cu[i]+lens[i]; offsets[i+1]=offsets[i]+cd(lens[i],64); }
  std::fill(offsets.begin()+n+1,offsets.end(),offsets[n]);
  std::int64_t o=0;
  const auto put=[&](const auto& values) { std::copy(values.begin(),values.end(),host_.begin()+o); o+=values.size(); };
  put(cu);
  const auto pairs=[&](std::int64_t block,std::int64_t rows,std::int32_t pad0,std::int32_t pad1) {
    std::int64_t j=0;
    for(std::int64_t i=0;i<n;++i) for(std::int64_t k=0;k<cd(lens[i],block);++k) {
      host_[o+2*j]=i; host_[o+2*j+1]=k; ++j;
    }
    for(;j<rows;++j) { host_[o+2*j]=pad0; host_[o+2*j+1]=pad1; }
    o+=2*rows;
  };
  pairs(64,max_chunks,0,1<<20); put(offsets); pairs(8,max_conv_blocks,-1,0);
  std::vector<std::int32_t> chunks(max_seqs,-1), modes(max_seqs,0), starts(max_seqs,0);
  for(std::int64_t i=0;i<n && !track_lens.empty();++i) if(track_lens[i]>=0) {
    const auto len=track_lens[i]-prefix[i];
    if(!track || conv_len<=0 || cache_chunk<=0 || len<=0 || len>lens[i] || destinations[i]<=0)
      throw std::invalid_argument("KDA graph has invalid prefix snapshot");
    chunks[i]=len%64 ? len/64 : -1;
    modes[i]=len%64 ? 2 : 1;
    starts[i]=cu[i]+len/cache_chunk*cache_chunk-conv_len;
  }
  put(chunks); put(modes); put(starts); host_[o++]=total;
  if(o!=static_cast<std::int64_t>(host_.size())) throw std::logic_error("KDA graph table size mismatch");
  packed.copy_(host_tensor(host_,at::kInt,packed.device()));
  batch.cache_indices.fill_(-1); batch.cache_indices.narrow(0,0,n).copy_(slots);
  std::vector<bool> initial(max_seqs,false);
  for(std::int64_t i=0;i<n;++i) initial[i]=prefix[i]>0;
  batch.has_initial_state.copy_(host_tensor(initial,at::kBool,packed.device()));
  track_dst.zero_();
  if(!destinations.empty()) track_dst.narrow(0,0,n).copy_(host_tensor(destinations,at::kLong,packed.device()));
  if(flashinfer_cu_seqlens.defined()) {
    flashinfer_cu_seqlens.copy_(batch.query_start_loc);
    // Empty padded sequences may read slot zero; FlashInfer rejects Triton's
    // negative state-slot sentinel.
    flashinfer_cache_indices.copy_(batch.cache_indices.clamp_min(0));
    if(track) {
      std::vector<std::int64_t> starts(max_seqs+1,0);
      std::vector<std::int32_t> mapped(num_tokens/64,-1);
      for(std::int64_t i=0;i<max_seqs;++i) {
        starts[i+1]=starts[i]+(i<n?lens[i]/64:0);
        if(chunks[i]>=0) {
          if(chunks[i]==0) throw std::invalid_argument("KDA tracked state precedes the first FlashInfer checkpoint");
          mapped[starts[i]+chunks[i]-1]=i;
        }
      }
      checkpoint_cu_starts.copy_(host_tensor(starts,at::kLong,packed.device()));
      checkpoint_indices.copy_(host_tensor(mapped,at::kInt,packed.device()));
    }
  }
}
at::Tensor KDAPrefillGraphMetadata::forward(const PackageKernels& kernels,
    const AutotuneTable& tuning, const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& conv, const at::Tensor& state, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& al, const at::Tensor& dt, std::optional<double> lower,
    const FlashInferKDAPrefill* prefill) const {
  if(input.size(0)!=num_tokens) throw std::invalid_argument("KDA graph input differs from captured bucket");
  if(bool(prefill)!=flashinfer_cu_seqlens.defined())
    throw std::invalid_argument("KDA graph tables and selected prefill backend disagree");
  const auto stream=reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(input.device().index()).stream());
  const auto launch=[&](const char* name,TritonLaunchArgs& args,std::array<std::uint32_t,3> grid,
      const char* options="{'debug': False, 'instrumentation_mode': ''}") {
    kernels.launch_triton(name,args,options,grid,stream);
  };
  const auto u=[](auto n){return static_cast<std::uint32_t>(n);};
  if(track) {
    TritonLaunchArgs x;
    x.pointer(conv).pointer(input).pointer(track_mode).pointer(track_conv_start).pointer(track_dst)
        .pointer(num_logical_tokens).integer(conv.stride(0)).integer(conv.stride(1))
        .integer(input.stride(0)).integer(conv.size(2)).constexpr_int(conv.size(1)).constexpr_int(1024);
    launch("_kda_track_conv_window_kernel",x,{u(max_seqs),u(cd(conv.size(2),1024)),1});
  }
  const auto H=state.size(1),V=state.size(2),K=state.size(3);
  // Q, K and V of equal width leave the convolution as three contiguous
  // planes, so the recurrence reads them without copies.
  const auto plane=V==K && input.size(1)==3*H*K ? H*K : 0;
  auto x=input.transpose(0,1), cache=conv.transpose(-1,-2);
  const auto own=plane && planes.defined() && planes.scalar_type()==input.scalar_type() &&
      planes.numel()>=3*num_tokens*plane;
  auto out=own ? planes.narrow(0,0,3*num_tokens*plane).view({3,num_tokens,plane}) :
      plane ? at::empty({3,num_tokens,plane},input.options()) : at::empty_like(x);
  if(plane && plane%8==0 && kernels.has_module("planar_causal_conv") && input.stride(1)==1 && input.stride(0)%8==0 &&
      input.scalar_type()==at::kBFloat16 && conv.scalar_type()==at::kBFloat16 && weight.is_contiguous() &&
      weight.size(1)==4 && conv.size(1)==3 && conv.stride(2)==1 && conv.stride(1)==conv.size(2)) {
    (void)tvm_ffi_call(reinterpret_cast<TVMFFISafeCallType>(
        kernels.tvm_function("planar_causal_conv","planar_causal_conv")),input.device(),
        input,weight,conv,batch.cache_indices,batch.has_initial_state,batch.query_start_loc,out);
  } else {
  TritonLaunchArgs args;
  args.pointer(x).pointer(weight).none().pointer(cache).pointer(batch.cache_indices)
      .pointer(batch.has_initial_state).pointer(batch.query_start_loc).pointer(out).pointer(conv_block_table)
      .constexpr_int(x.size(0)).annotated_int32(num_tokens).constexpr_int(cache.size(0))
      .constexpr_int(0).constexpr_int(x.stride(0)).constexpr_int(x.stride(1))
      .constexpr_int(weight.stride(0)).constexpr_int(weight.stride(1))
      .constexpr_int(cache.stride(0)).constexpr_int(cache.stride(1)).constexpr_int(cache.stride(2))
      .constexpr_int(0).constexpr_int(plane ? 1 : out.stride(0))
      .constexpr_int(plane ? plane : out.stride(1)).constexpr_int(-1)
      .constexpr_bool(false).constexpr_int(weight.size(1)).constexpr_bool(true).constexpr_bool(true)
      .constexpr_bool(true).constexpr_bool(true).constexpr_bool(true).constexpr_int(pow2(weight.size(1)-1))
      .constexpr_int(8).constexpr_int(256).constexpr_bool(true).constexpr_int(plane);
  launch("_causal_conv1d_fwd_kernel",args,{u(max_conv_blocks),1,u(cd(x.size(0),256))},
      "{'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}");
  }
  const auto part=[&](std::int64_t i,std::int64_t width) {
    return (plane ? out[i] : out.transpose(0,1).narrow(1,i*H*K,H*width)).view({1,num_tokens,H,width});
  };
  auto q=part(0,K), k=part(1,K), v=part(2,V);
  auto snapshots=track?at::empty({max_seqs,H,V,K},state.options()):at::Tensor();
  at::Tensor result;
  if(prefill) {
    const auto pad=[&](const at::Tensor& t) {
      if(num_tokens>max_seqs) return t;
      auto shape=t.sizes().vec(); shape[1]=num_tokens+1;
      auto padded=at::zeros(shape,t.options());
      padded.narrow(1,0,num_tokens).copy_(t);
      return padded;
    };
    // A trailing token outside cu_seqlens preserves FlashInfer's packed
    // prefill dispatch for small buckets.
    FlashInferKDAPrefill::Checkpoints ckpt{snapshots,checkpoint_rows,
        checkpoint_cu_starts,checkpoint_indices,64,true};
    result=prefill->forward(pad(q),pad(k),pad(v),pad(a.reshape({1,num_tokens,H,K})),
        pad(b.reshape({1,num_tokens,H})),al,dt,state,flashinfer_cache_indices,
        flashinfer_cu_seqlens,track?&ckpt:nullptr).narrow(1,0,num_tokens);
  } else {
    // Upstream selects the solve and recurrence kernels from the padded graph
    // table. Removing unused rows must preserve the same floating-point path.
    const auto selection_chunks = cd(num_tokens, 64) +
        std::max(max_seqs, kda_prefill_graph_request_limit(num_tokens));
    result=KDAKernelDispatcher(kernels).extend(tuning,q,k,v,a,b,al,dt,state,batch,lower,
        snapshots,track?track_chunk_idx:at::Tensor(),nullptr,selection_chunks).output;
  }
  if(track) {
    TritonLaunchArgs t;
    t.pointer(state).pointer(snapshots).pointer(track_mode).pointer(track_dst).pointer(batch.cache_indices)
        .integer(state.stride(0)).integer(snapshots.stride(0)).integer(H*V*K).constexpr_int(1024);
    launch("_kda_track_ssm_kernel",t,{u(max_seqs),u(cd(H*V*K,1024)),1});
  }
  // Zeroed as 8-byte words when the layout allows it: the same bits.
  auto masked=viewable_as_words(result,8) ? result.view(at::kLong) : result;
  masked.masked_fill_((token_index>=num_logical_tokens).view({1,-1,1,1}),0);
  return result;
}
}  // namespace qvac_grid
