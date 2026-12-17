#include "qvac_grid/models/deepseek_v41/deepseek_v41_sparse_attention.h"
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/layers/radix_attention.h"
namespace qvac_grid {
namespace {
// The SM100 swapab decode attention kernels.
constexpr auto kSwapabPartial=
    "sglang.kernels.ops.attention.dsv4.decode_attention_sm100_gluon.partial_gluon";
constexpr auto kSwapabCombine="sglang.kernels.ops.attention.dsv4.decode_attention_sm100._combine";
constexpr auto kSwapabOptions="{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
// swapab_attention uses one MMA N tile per head group; 32 heads use two groups.
constexpr std::int64_t kSwapabHeads=16,kSwapabHeadDim=512,kSwapabBlock=64;
// KVLayout.V4 stores 448 FP8 NoPE bytes, 64 BF16 RoPE bytes, seven UE8M0
// scales and one pad byte per token. Each scale covers 64 values.
constexpr std::int64_t kV4DataBytes=576,kV4ScaleBytes=8,kV4Tile=64;
constexpr std::int64_t kV4TokenBytes=kV4DataBytes+kV4ScaleBytes;
std::int64_t cdiv(std::int64_t a,std::int64_t b) {return (a+b-1)/b;}
std::int64_t next_power_of_2(std::int64_t n) {
  std::int64_t p=1;
  while(p<n)p<<=1;
  return p;
}
at::Tensor i32(const std::vector<std::int64_t>& v,const at::Device& device) {
  return host_tensor(std::vector<std::int32_t>(v.begin(),v.end()),at::kInt,device);
}
void metadata(const at::Tensor& t,const at::Device& d,std::int64_t dim,at::ScalarType type) {
  if(t.device()!=d || t.dim()!=dim || t.scalar_type()!=type || !t.is_contiguous())
    throw std::invalid_argument("invalid V4.1 sparse attention metadata");
}
}
DeepseekV41SparsePrefill::DeepseekV41SparsePrefill(const PackageKernels& kernels,
    DeepseekAotOps& ops,const std::vector<std::int64_t>& lengths,
    const std::vector<std::int64_t>& extend,const at::Tensor& positions,
    const at::Tensor& requests,const at::Tensor& table,const at::Tensor& mapping,
    std::int64_t window,std::int64_t page):ops_(&ops),window_(window),page_(page),
    rows_(positions.numel()),lengths_(lengths) {
  const auto device=positions.device();
  if(!device.is_cuda() || device.index()!=kernels.device_index() || lengths.empty() ||
     lengths.size()!=extend.size() || window<=0 || page<=0 || page%2)
    throw std::invalid_argument("invalid V4.1 sparse prefill geometry");
  metadata(positions,device,1,at::kInt);metadata(requests,device,1,at::kInt);
  metadata(table,device,2,at::kInt);metadata(mapping,device,1,at::kLong);
  if(requests.numel()!=static_cast<std::int64_t>(lengths.size()))
    throw std::invalid_argument("V4.1 sparse prefill request count mismatch");
  std::vector<std::int64_t> starts{0},gather,offsets{0};
  for(std::size_t r=0;r<lengths.size();++r) {
    if(extend[r]<=0 || lengths[r]<extend[r] || lengths[r]>table.size(1))
      throw std::invalid_argument("invalid V4.1 sparse prefill sequence extent");
    starts.push_back(starts.back()+extend[r]);
    gather.push_back(std::min(lengths[r],extend[r]+window-1));
    offsets.push_back(offsets.back()+gather.back());
  }
  if(starts.back()>rows_ || offsets.back()>std::numeric_limits<std::int32_t>::max())
    throw std::invalid_argument("V4.1 sparse prefill rows or workspace overflow");
  seq_=i32(lengths,device);starts_=i32(starts,device);positions_=positions;
  gather_lengths_=i32(gather,device);swa_offsets_=i32(offsets,device);
  auto first=seq_-gather_lengths_;
  swa_slots_=at::empty({offsets.back()},seq_.options());
  TritonLaunchArgs a;
  a.pointer(swa_slots_).pointer(first).pointer(gather_lengths_).pointer(swa_offsets_)
      .pointer(requests).pointer(table).integer(table.stride(0)).pointer(mapping);
  kernels.launch_triton("_build_swa_token_ids_kernel",a,
      "{'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(lengths.size()),128,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  c0_=ops_->combine_topk_swa_indices(at::zeros({rows_,1},seq_.options()),starts_,
      positions_,seq_,gather_lengths_,at::zeros_like(seq_),swa_offsets_.narrow(0,0,lengths.size()),1,window_,0);
}
const DeepseekV41SparsePrefill::Gather& DeepseekV41SparsePrefill::compressed(
    std::int64_t ratio,const at::Tensor& pages) {
  if(ratio!=1 && ratio!=2)throw std::invalid_argument("unsupported V4.1 compressed ratio");
  metadata(pages,seq_.device(),2,at::kInt);
  if(pages.size(0)<rows_ || pages.size(1)*(page_/ratio)<*std::max_element(lengths_.begin(),lengths_.end())/ratio)
    throw std::invalid_argument("V4.1 sparse prefill page table is too small");
  if(auto it=compressed_.find(ratio);it!=compressed_.end())return it->second;
  std::vector<std::int64_t> lengths;std::int64_t total=0;
  for(auto n:lengths_) {lengths.push_back(n/ratio);total+=n/ratio;}
  if(total>std::numeric_limits<std::int32_t>::max())throw std::overflow_error("V4.1 compressed gather overflow");
  auto lens=i32(lengths,seq_.device()),base=lens.cumsum(0,at::kInt)-lens;
  auto requests=at::repeat_interleave(at::arange(lengths.size(),seq_.options().dtype(at::kLong)),lens,0,total);
  auto pos=at::arange(total,requests.options())-base.index_select(0,requests);
  auto first=starts_.narrow(0,0,lengths.size()).clamp_max(rows_-1).to(at::kLong).index_select(0,requests);
  auto ids=pages.index({first,at::floor_divide(pos,page_/ratio)});
  auto slots=(ids*(page_/ratio)+at::remainder(pos,page_/ratio)).to(at::kInt).clamp_min(0);
  return compressed_.emplace(ratio,Gather{slots,base,total+swa_offsets_.narrow(0,0,lengths.size())}).first->second;
}
std::pair<at::Tensor,at::Tensor> DeepseekV41SparsePrefill::indices(
    std::int64_t ratio,const at::Tensor& pages,const at::Tensor& raw) {
  if(!ratio)return c0_;
  const auto& g=compressed(ratio,pages);
  return ops_->combine_topk_swa_indices(raw,starts_,positions_,seq_,gather_lengths_,g.compressed_base,g.swa_base,ratio,window_);
}
at::Tensor DeepseekV41SparsePrefill::forward(FlashMlaAot& flash,const at::Tensor& q,
    const at::Tensor& sink,const at::Tensor& swa,const at::Tensor& extra,
    std::int64_t ratio,const at::Tensor& pages,const at::Tensor& raw,
    const RadixAttention& layer,ForwardBatch& batch,
    AttentionHeadPadding* query_padding,const at::Tensor& padded_sink) {
  if(q.dim()!=3 || q.size(0)!=rows_ || q.size(2)!=512 || q.scalar_type()!=at::kBFloat16 ||
     q.device()!=seq_.device() || sink.dim()!=1 || sink.numel()!=q.size(1))
    throw std::invalid_argument("unsupported V4.1 sparse prefill query layout");
  auto g=gather(q,swa,extra,ratio,pages,raw);
  const auto heads=q.size(1),padded=(heads+63)/64*64;
  auto query=query_padding?query_padding->query(q,padded):
      (heads==padded?q:at::constant_pad_nd(q,{0,0,0,padded-heads},0));
  auto sinks=padded_sink.defined()?padded_sink:AttentionHeadPadding::sink(sink,padded);
  if(sinks.dim()!=1 || sinks.numel()!=padded)
    throw std::invalid_argument("invalid pre-padded sparse prefill sink");
  DSV4AttentionArgs args;args.kernels=&flash;args.kv=g.kv;
  args.indices=g.indices.unsqueeze(1);args.lengths=g.lengths;args.sink=sinks;
  return layer.forward(query,{}, {},batch,true,&args).narrow(1,0,heads);
}
std::pair<at::Tensor,at::Tensor> DeepseekV41SparsePrefill::forward_mega(FlashMlaAot& flash,
    const at::Tensor& q,const at::Tensor& sink,const at::Tensor& swa,const at::Tensor& extra,
    std::int64_t ratio,const at::Tensor& pages,const at::Tensor& raw,
    const at::Tensor& cos_sin_cache,std::int64_t wv_groups) {
  if(q.dim()!=3 || q.size(0)!=rows_ || q.size(1)!=64 || q.size(2)!=512 ||
     q.scalar_type()!=at::kBFloat16 || q.device()!=seq_.device() || q.stride(1)!=512 ||
     sink.dim()!=1 || sink.numel()!=64 || sink.scalar_type()!=at::kFloat)
    throw std::invalid_argument("unsupported V4.1 MegaAttention prefill query layout");
  auto g=gather(q,swa,extra,ratio,pages,raw);
  auto out=flash.mega_prefill(q,g.kv,g.indices.unsqueeze(1),1.0/std::sqrt(512.0),512,sink,
      g.lengths,positions_,cos_sin_cache,cos_sin_cache.size(1),wv_groups);
  if(out.size()<2)throw std::runtime_error("FlashMLA MegaAttention returned no output");
  return {out[0],out[1]};
}
DeepseekV41SparsePrefill::Gathered DeepseekV41SparsePrefill::gather(const at::Tensor& q,
    const at::Tensor& swa,const at::Tensor& extra,std::int64_t ratio,const at::Tensor& pages,
    const at::Tensor& raw) {
  auto [idx,lens]=indices(ratio,pages,raw);
  const auto* g=ratio?&compressed(ratio,pages):nullptr;
  const auto n=g?g->slots.numel():0,total=n+swa_slots_.numel();
  if(!workspace_.defined() || workspace_.size(0)<total) {
    workspace_=at::empty({total,1,q.size(2)},q.options());head_cache_=head_slots_=nullptr;
  }
  auto workspace=workspace_.narrow(0,0,total);
  if(g) {
    if(head_cache_!=extra.data_ptr() || head_slots_!=g->slots.data_ptr() || head_rows_!=n)
      (void)ops_->dequantize_k_cache_paged(extra,g->slots,page_/ratio,workspace.narrow(0,0,n));
    head_cache_=extra.data_ptr();head_slots_=g->slots.data_ptr();head_rows_=n;
  } else head_cache_=head_slots_=nullptr;
  (void)ops_->dequantize_k_cache_paged(swa,swa_slots_,page_,workspace.narrow(0,n,swa_slots_.numel()));
  return {workspace,idx,lens};
}
std::unique_ptr<DeepseekV41SwapabAttention> DeepseekV41SwapabAttention::from_package(
    const PackageKernels& kernels) {
  const auto& files=kernels.manifest().data_files();
  if(std::none_of(files.begin(),files.end(),[](const auto& f){return f.name=="kernel_dispatch";}))
    return nullptr;
  const auto& dispatch=kernels.data("kernel_dispatch").object();
  const auto it=dispatch.find("dsv41_decode_attention");
  if(it==dispatch.end())return nullptr;
  const auto& entry=it->second.object();
  const auto& backend=entry.at("backend").string();
  if(backend=="flashmla")return nullptr;
  if(backend!="swapab_gluon")
    throw std::invalid_argument("unsupported package dsv41_decode_attention backend: "+backend);
  if(!kernels.runtime_compile_enabled())
    throw std::invalid_argument("package dsv41_decode_attention swapab_gluon needs "
                                "triton_runtime_compile (Gluon/Triton kernels compile at run time)");
  return std::make_unique<DeepseekV41SwapabAttention>(kernels,entry.at("max_rows").integer());
}
DeepseekV41SwapabAttention::DeepseekV41SwapabAttention(const PackageKernels& kernels,
    std::int64_t max_rows):kernels_(&kernels),max_rows_(max_rows) {
  if(max_rows_<=0)throw std::invalid_argument("package dsv41_decode_attention max_rows must be positive");
}
bool DeepseekV41SwapabAttention::selects(const at::Tensor& q,const at::Tensor& kv,
    const at::Tensor& extra,ForwardMode mode) const {
  // Decode, target verify and draft extend v2 only. Query width fixes the
  // head dimension.
  if(!is_decode(mode) && !is_target_verify(mode) && !is_draft_extend_v2(mode))return false;
  if(q.dim()<2 || kv.dim()<1)return false;
  const auto rows=q.size(0),heads=q.size(-2);
  return 0<rows && rows<=max_rows_ &&
      (heads==kSwapabHeads || heads==2*kSwapabHeads) &&
      q.scalar_type()==at::kBFloat16 && q.size(-1)==kSwapabHeadDim &&
      kv.size(-1)==kV4TokenBytes && (!extra.defined() || extra.size(-1)==kV4TokenBytes);
}
at::Tensor DeepseekV41SwapabAttention::forward(const at::Tensor& q,const at::Tensor& kv,
    const at::Tensor& indices,const at::Tensor& lengths,const at::Tensor& sink,
    const at::Tensor& extra_kv,const at::Tensor& extra_indices,const at::Tensor& extra_lengths) const {
  // swapab_attention's argument checks.
  if(q.dim()!=3 || q.size(0)<=0 || q.size(0)>max_rows_ || q.size(2)!=kSwapabHeadDim ||
     (q.size(1)!=kSwapabHeads && q.size(1)!=2*kSwapabHeads) ||
     q.scalar_type()!=at::kBFloat16 || q.stride(-1)!=1)
    throw std::invalid_argument("unsupported swapab attention query");
  const auto b=q.size(0),h=q.size(1),head_groups=h/kSwapabHeads;
  auto check_cache=[&](const at::Tensor& cache,const at::Tensor& idx,const at::Tensor& len) {
    if(cache.dim()!=4 || cache.size(-1)!=kV4TokenBytes || cache.device()!=q.device() ||
       (cache.scalar_type()!=at::kByte && cache.scalar_type()!=at::kFloat8_e4m3fn))
      throw std::invalid_argument("swapab attention needs the V4 KV layout");
    if(idx.dim()!=2 || idx.size(0)!=b || idx.size(1)<=0 || idx.stride(-1)!=1 ||
       idx.scalar_type()!=at::kInt || len.numel()!=b || !len.is_contiguous() ||
       len.scalar_type()!=at::kInt)
      throw std::invalid_argument("invalid swapab attention indices");
  };
  check_cache(kv,indices,lengths);
  if(sink.dim()!=1 || sink.stride(0)!=1 || sink.numel()<h)
    throw std::invalid_argument("invalid swapab attention sink");
  const auto nk=indices.size(1);
  const auto ne=extra_kv.defined()?extra_indices.size(1):std::int64_t{0};
  if(extra_kv.defined())check_cache(extra_kv,extra_indices,extra_lengths);
  else if(extra_indices.defined() || extra_lengths.defined())
    throw std::invalid_argument("swapab attention extra indices without an extra cache");
  // Without a second range, reuse the first; NE = 0.
  const auto& ekv=extra_kv.defined()?extra_kv:kv;
  const auto& eidx=extra_kv.defined()?extra_indices:indices;
  const auto& elen=extra_kv.defined()?extra_lengths:lengths;
  const auto k=kv.view(at::kByte),e=ekv.view(at::kByte);
  const auto kt=cdiv(nk,kSwapabBlock),nt=kt+cdiv(ne,kSwapabBlock);
  const auto f32=q.options().dtype(at::kFloat);
  auto partial=at::empty({b,nt,h,kSwapabHeadDim},f32);
  auto maximum=at::empty({b,nt,h},f32);
  auto sums=at::empty_like(maximum);
  auto out=at::empty({b,h,kSwapabHeadDim},q.options());
  const auto stream=reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream());
  TritonLaunchArgs a;
  a.pointer(q).pointer(k).pointer(e).pointer(indices).pointer(eidx).pointer(lengths).pointer(elen)
      .pointer(partial).pointer(maximum).pointer(sums)
      .constexpr_int(q.stride(0)).constexpr_int(q.stride(-2))          // QS, QH
      .constexpr_int(indices.stride(0)).constexpr_int(eidx.stride(0))  // IS, EIS
      .constexpr_int(k.size(1)).constexpr_int(k.stride(0))             // KP, KS
      .constexpr_int(e.size(1)).constexpr_int(e.stride(0))             // EP, ES
      .constexpr_int(nk).constexpr_int(ne).constexpr_int(nt).constexpr_int(kt)
      .constexpr_int(kSwapabBlock).constexpr_int(kSwapabHeads)        // BT, H
      // The double-precision softmax scale is part of the specialization key.
      .constexpr_float(std::pow(static_cast<double>(kSwapabHeadDim),-0.5))
      .constexpr_int(k.size(0)*k.size(1)).constexpr_int(e.size(0)*e.size(1))  // KTOKENS, ETOKENS
      .constexpr_bool(true).constexpr_bool(true)                       // COMPENSATE, SWAP_AB
      .constexpr_int(kV4DataBytes).constexpr_int(kV4ScaleBytes).constexpr_int(kV4Tile)
      .constexpr_int(head_groups);                                     // HG (includes default 1)
  kernels_->launch_triton(kSwapabPartial,a,kSwapabOptions,
      {static_cast<std::uint32_t>(b),static_cast<std::uint32_t>(nt),
       static_cast<std::uint32_t>(head_groups)},stream);
  // Without inv_rope, pass out as FREQS/POSITIONS and set ROPE_DIM to 0.
  const auto bd=ne?std::int64_t{64}:kSwapabHeadDim;
  TritonLaunchArgs c;
  c.pointer(partial).pointer(maximum).pointer(sums).pointer(sink).pointer(out)
      .pointer(out).pointer(out)
      .constexpr_int(out.stride(0)).constexpr_int(0)                   // FREQ_STRIDE, ROPE_DIM
      .constexpr_int(nt).constexpr_int(next_power_of_2(nt)).constexpr_int(h).constexpr_int(bd);
  kernels_->launch_triton(kSwapabCombine,c,kSwapabOptions,
      {static_cast<std::uint32_t>(b),static_cast<std::uint32_t>(h),
       static_cast<std::uint32_t>(cdiv(kSwapabHeadDim,bd))},stream);
  return out;
}
at::Tensor deepseek_v41_sparse_decode(FlashMlaAot& flash,const at::Tensor& q,
    const at::Tensor& sink,const at::Tensor& swa,const at::Tensor& swa_indices,
    const at::Tensor& swa_lengths,std::int64_t page,const at::Tensor& extra,
    const at::Tensor& extra_indices,const at::Tensor& extra_lengths,std::int64_t ratio,
    DeepseekV41DecodeSchedule& schedule,const RadixAttention& layer,ForwardBatch& batch,
    AttentionHeadPadding* query_padding,const at::Tensor& padded_sink,
    const DeepseekV41SwapabAttention* swapab) {
  if(q.dim()!=3 || q.size(2)!=512 || q.scalar_type()!=at::kBFloat16 ||
     sink.dim()!=1 || sink.numel()!=q.size(1) || page<=0 ||
     (ratio!=0 && ratio!=1 && ratio!=2) || (ratio && page%ratio))
    throw std::invalid_argument("unsupported V4.1 paged attention geometry");
  const auto d=q.device();
  metadata(swa_indices,d,2,at::kInt);metadata(swa_lengths,d,1,at::kInt);
  if(swa_indices.size(0)!=q.size(0) || swa_lengths.numel()!=q.size(0) || swa_indices.size(1)%64)
    throw std::invalid_argument("invalid V4.1 paged SWA indices");
  auto cache_view=[&](const at::Tensor& cache,std::int64_t p) {
    if(cache.device()!=d || cache.dim()!=2 || cache.scalar_type()!=at::kByte || cache.size(1)<p*584)
      throw std::invalid_argument("unsupported V4.1 paged KV layout");
    return cache.narrow(1,0,p*584).view({cache.size(0),p,1,584});
  };
  at::Tensor ec,ei,el;
  if(ratio) {
    metadata(extra_indices,d,2,at::kInt);metadata(extra_lengths,d,1,at::kInt);
    if(extra_indices.size(0)!=q.size(0) || extra_lengths.numel()!=q.size(0) || extra_indices.size(1)%64)
      throw std::invalid_argument("invalid V4.1 paged compressed indices");
    ec=cache_view(extra,page/ratio);ei=extra_indices.unsqueeze(1);el=extra_lengths;
  }
  // Select swapab attention on real heads before FlashMLA, using the same
  // caches and indices.
  if(swapab) {
    auto kv=cache_view(swa,page);
    if(swapab->selects(q,kv,ec,batch.forward_mode))
      return swapab->forward(q,kv,swa_indices,swa_lengths,sink,ec,
          ratio?extra_indices:at::Tensor{},ratio?extra_lengths:at::Tensor{});
  }
  // Local Q heads are padded to 64 for Hopper decode, leaving real heads
  // untouched and slicing them before inverse RoPE/output projection.
  const auto heads=q.size(1),padded=(heads+63)/64*64;
  auto query=query_padding?query_padding->query(q,padded):
      (heads==padded?q:at::constant_pad_nd(q,{0,0,0,padded-heads},0));
  auto sinks=padded_sink.defined()?padded_sink:AttentionHeadPadding::sink(sink,padded);
  if(sinks.device()!=sink.device() || sinks.scalar_type()!=sink.scalar_type() ||
     sinks.dim()!=1 || sinks.numel()!=padded || !sinks.is_contiguous())
    throw std::invalid_argument("invalid pre-padded attention sink");
  DSV4AttentionArgs args;args.kernels=&flash;args.paged=true;
  args.kv=cache_view(swa,page);args.indices=swa_indices.unsqueeze(1);
  args.lengths=swa_lengths;args.sink=sinks;
  args.scheduler=&schedule.metadata;args.splits=&schedule.splits;
  args.extra_cache=ec;args.extra_indices=ei;args.extra_lengths=el;
  return layer.forward(query.unsqueeze(1),{}, {},batch,true,&args).squeeze(1).narrow(1,0,heads);
}
}  // namespace qvac_grid
