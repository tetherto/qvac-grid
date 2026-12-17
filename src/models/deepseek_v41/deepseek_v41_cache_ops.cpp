#include "qvac_grid/models/deepseek_v41/deepseek_v41_cache_ops.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <tvm/ffi/function.h>
#include <limits>
namespace qvac_grid {
namespace {
constexpr auto options="{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
constexpr auto defaults="{'debug': False, 'instrumentation_mode': ''}";
void cache_inputs(const PackageKernels& kernels,const at::Tensor& cache,const at::Tensor& slots,std::int64_t page) {
  if(!cache.is_cuda() || cache.get_device()!=kernels.device_index() || cache.scalar_type()!=at::kByte ||
     cache.dim()!=2 || cache.stride(1)!=1 || page<=0 ||
     slots.device()!=cache.device() || slots.scalar_type()!=at::kLong || slots.dim()!=1 || !slots.is_contiguous())
    throw std::invalid_argument("invalid V4.1 cache/slot layout");
}
void launch(const PackageKernels& k,const char* name,TritonLaunchArgs& args,std::int64_t n,const char* opts=options) {
  if(n) k.launch_triton(name,args,opts,{static_cast<std::uint32_t>(n),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
}
}
DeepseekV41CacheOps::DeepseekV41CacheOps(const PackageKernels& kernels)
    : kernels_(&kernels),
      index_dequant_table_(at::tensor(
          {0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.},
          at::TensorOptions().dtype(at::kFloat))
          .to(at::Device(at::kCUDA, kernels.device_index()))) {}
void DeepseekV41CacheOps::store_index(const at::Tensor& input,at::Tensor cache,const at::Tensor& loc,std::int64_t page) const {
  cache_inputs(*kernels_,cache,loc,page);
  if(cache.size(1)!=page*68 || input.device()!=cache.device() || input.scalar_type()!=at::kBFloat16 ||
     input.sizes()!=at::IntArrayRef({loc.numel(),128})) throw std::invalid_argument("invalid V4.1 FP4 index store");
  c10::cuda::CUDAGuard guard(cache.device());
  auto x=input.contiguous(),payload=at::empty({x.size(0),64},x.options().dtype(at::kChar)),scale=at::empty({x.size(0)},x.options().dtype(at::kInt));
  TritonLaunchArgs q;q.pointer(x).pointer(payload).pointer(scale).constexpr_int(128).constexpr_int(32).constexpr_bool(true);
  launch(*kernels_,"_quantize_fp4_indexer_kernel",q,x.size(0),defaults);
  TritonLaunchArgs s;s.pointer(payload.view(at::kByte)).pointer(scale).pointer(cache).pointer(loc).constexpr_int(page).constexpr_int(cache.stride(0)).constexpr_int(64);
  launch(*kernels_,"_store_fp4_index_k_cache_kernel",s,x.size(0),defaults);
}
std::pair<at::Tensor,at::Tensor> DeepseekV41CacheOps::gather_index(const at::Tensor& cache,const at::Tensor& slots,std::int64_t page) const {
  cache_inputs(*kernels_,cache,slots,page);
  if(cache.size(1)!=page*68 || cache.stride(0)%4) throw std::invalid_argument("invalid V4.1 index cache geometry");
  c10::cuda::CUDAGuard guard(cache.device());
  // DeepGEMM's MQA-logits TMA reads scales in groups of 4: pad the allocation.
  const auto n=slots.numel();
  auto words=cache.view(at::kInt),payload=at::empty({n,16},cache.options().dtype(at::kInt)),
       scales=at::empty({(n+3)/4*4},payload.options()).narrow(0,0,n);
  TritonLaunchArgs a;a.pointer(words).integer(words.stride(0)).pointer(slots).pointer(payload).pointer(scales).integer(n).constexpr_int(page).constexpr_int(64);
  launch(*kernels_,"_gather_fp4_index_k_kernel",a,(n+63)/64);
  return {payload.view(at::kChar),scales};
}
at::Tensor DeepseekV41CacheOps::dequant_index(const at::Tensor& cache,const at::Tensor& slots,std::int64_t page) const {
  // Keep the FP4 dequant table resident across prefill requests.
  auto [payload,scale]=gather_index(cache,slots,page);
  auto u=payload.view(at::kByte),codes=at::stack({at::bitwise_and(u,15),at::bitwise_and(at::bitwise_right_shift(u,4),15)},-1).flatten(1).to(at::kLong);
  auto exp=at::bitwise_and(scale.contiguous().view(at::kByte).view({slots.numel(),4}).to(at::kInt),255);
  // exp2 in LibTorch uses Jiterator/NVRTC. Construct exactly the same power
  // of two through ATen integer bits, including exponent zero's subnormal.
  auto bits=at::bitwise_left_shift(exp,23);
  bits.masked_fill_(exp==0,0x00400000);
  auto scales=at::repeat_interleave(bits.view(at::kFloat),32,1);
  return (index_dequant_table_.index_select(0,codes.flatten()).view(codes.sizes())*scales).to(at::kBFloat16);
}
void DeepseekV41CacheOps::store_compressed(const at::Tensor& x,at::Tensor cache,const at::Tensor& slots,std::int64_t page) const {
  cache_inputs(*kernels_,cache,slots,page);
  if(x.device()!=cache.device() || x.scalar_type()!=at::kBFloat16 || x.sizes()!=at::IntArrayRef({slots.numel(),512}) || !x.is_contiguous())
    throw std::invalid_argument("unsupported V4.1 V4-layout store input (requires BF16 width 512)");
  const KernelArtifactRecord* record=nullptr;
  for(const auto& r:kernels_->package()->manifest().artifacts()) {
    auto match=[&](const char* key,const std::string& v){auto i=r.selectors.find(key);return i!=r.selectors.end()&&i->second==v;};
    if(match("operation_family","dsv4_store_flashmla") && match("page_size",std::to_string(page)) && match("layout","V4")) {
      if(record)throw std::runtime_error("ambiguous V4 cache store package specialization");record=&r;
    }
  }
  if(!record)throw std::runtime_error("missing V4 cache store specialization for page size "+std::to_string(page));
  if(cache.size(1)<page*584)throw std::invalid_argument("undersized V4 cache page");
  tvm_bridge::DlView xv(x),cv(cache),sv(slots);tvm_bridge::StreamScope stream(x.device());
  tvm::ffi::Function::InvokeExternC(nullptr,kernels_->tvm_function(record->operation,"run"),xv.view(),cv.view(),sv.view());
}
std::pair<at::Tensor,at::Tensor> DeepseekV41CacheOps::extend_partners(
    const at::Tensor& kv,const at::Tensor& scores,const at::Tensor& req,
    const at::Tensor& pos,const at::Tensor& pad,at::Tensor state,std::int64_t ring) const {
  if(kv.dim()!=2 || kv.scalar_type()!=at::kFloat || scores.sizes()!=kv.sizes() || scores.scalar_type()!=at::kFloat ||
     state.dim()!=2 || state.scalar_type()!=at::kFloat || state.size(1)!=2*kv.size(1) || ring<=0 ||
     scores.device()!=kv.device() || state.device()!=kv.device())throw std::invalid_argument("invalid V4.1 extend pair state");
  for(const auto* v:{&req,&pos,&pad}) if(v->dim()!=1 || v->numel()!=kv.size(0) || v->device()!=kv.device())
    throw std::invalid_argument("invalid V4.1 extend pair metadata");
  if(req.scalar_type()!=at::kLong || pos.scalar_type()!=at::kLong || pad.scalar_type()!=at::kBool)
    throw std::invalid_argument("invalid V4.1 extend pair metadata dtype");
  const auto n=kv.size(0),d=kv.size(1);
  if(!n)return {kv,scores};
  auto read_pos=(pos-1).masked_fill(pad,-1);
  auto read_loc=(req*ring+at::remainder(read_pos,ring)).masked_fill(read_pos<0,state.size(0)-1);
  auto carried=state.index_select(0,read_loc);
  auto in_batch=at::zeros_like(pad);
  if(n>1)in_batch.narrow(0,1,n-1).copy_((req.narrow(0,1,n-1)==req.narrow(0,0,n-1)) &
      (pos.narrow(0,1,n-1)==pos.narrow(0,0,n-1)+1) & ~pad.narrow(0,1,n-1) & ~pad.narrow(0,0,n-1));
  auto pk=at::where(in_batch.unsqueeze(1),at::roll(kv,{1},{0}),carried.narrow(1,0,d));
  auto ps=at::where(in_batch.unsqueeze(1),at::roll(scores,{1},{0}),carried.narrow(1,d,d));
  auto keep=~pad;
  if(n>ring)keep.narrow(0,0,n-ring).bitwise_and_((req.narrow(0,0,n-ring)!=req.narrow(0,ring,n-ring)) | pad.narrow(0,ring,n-ring));
  auto write_pos=pos.masked_fill(~keep,-1);
  auto write_loc=(req*ring+at::remainder(write_pos,ring)).masked_fill(write_pos<0,state.size(0)-1);
  state.index_put_({write_loc},at::cat({kv,scores},1));
  state[-1].narrow(0,0,d).zero_();state[-1].narrow(0,d,d).fill_(-std::numeric_limits<float>::infinity());
  return {pk,ps};
}
DeepseekV41CacheOps::PairResult DeepseekV41CacheOps::decode_pair(const at::Tensor& kv,const at::Tensor& score,
    const at::Tensor& pos,const at::Tensor& raw,const at::Tensor& loc,const at::Tensor& req,at::Tensor state,std::int64_t ring) const {
  if(!kv.is_cuda() || kv.get_device()!=kernels_->device_index() || kv.dim()!=2 || kv.scalar_type()!=at::kFloat || !kv.is_contiguous() ||
     score.device()!=kv.device() || score.scalar_type()!=at::kFloat || score.sizes()!=kv.sizes() || !score.is_contiguous() ||
     state.device()!=kv.device() || state.scalar_type()!=at::kFloat || state.dim()!=2 || state.size(1)!=2*kv.size(1) || !state.is_contiguous() || ring<=0)
    throw std::invalid_argument("invalid V4.1 pair pool inputs");
  for(const auto* v:{&pos,&raw,&loc,&req}) if(v->device()!=kv.device() || v->scalar_type()!=at::kLong || v->dim()!=1 || v->numel()!=kv.size(0) || !v->is_contiguous())
    throw std::invalid_argument("invalid V4.1 pair metadata");
  c10::cuda::CUDAGuard guard(kv.device());
  PairResult out{at::empty_like(kv),at::empty_like(pos),at::empty_like(loc)};
  auto sk=state.narrow(1,0,kv.size(1)),ss=state.narrow(1,kv.size(1),kv.size(1));
  std::int64_t block=1;while(block<kv.size(1))block*=2;
  TritonLaunchArgs a;a.pointer(kv).pointer(score).pointer(pos).pointer(raw).pointer(loc).pointer(req).pointer(sk).pointer(ss)
   .pointer(out.pooled).pointer(out.positions).pointer(out.locations).integer(state.size(0)-1)
   .constexpr_int(ring).constexpr_int(sk.stride(0)).constexpr_int(ss.stride(0)).constexpr_int(kv.size(1)).constexpr_int(block);
  launch(*kernels_,"_c2_decode_pool_kernel",a,kv.size(0));return out;
}
}  // namespace qvac_grid
