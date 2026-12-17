#include "qvac_grid/models/deepseek_v41/deepseek_v41_fused_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <stdexcept>
namespace qvac_grid {
namespace {
void device_tensor(const PackageKernels& k,const at::Tensor& t,const char* what) {
  if(!t.defined() || !t.is_cuda() || t.get_device()!=k.device_index())
    throw std::invalid_argument(std::string("V4.1 fused kernel input on the wrong device: ")+what);
}
void index_vector(const PackageKernels& k,const at::Tensor& t,std::int64_t n,bool allow_int32,const char* what) {
  device_tensor(k,t,what);
  if(t.dim()!=1 || t.size(0)!=n || !t.is_contiguous() ||
     (t.scalar_type()!=at::kLong && (!allow_int32 || t.scalar_type()!=at::kInt)))
    throw std::invalid_argument(std::string("invalid V4.1 fused kernel index vector: ")+what);
}
void freqs_table(const PackageKernels& k,const at::Tensor& f,std::int64_t rope) {
  device_tensor(k,f,"freqs");
  if(f.dim()!=2 || f.size(1)!=rope || f.scalar_type()!=at::kFloat || !f.is_contiguous())
    throw std::invalid_argument("V4.1 fused kernels take contiguous FP32 [max_pos, rope_dim] freqs");
}
std::int64_t page_bytes_v4(std::int64_t page) {
  // deepseek_v4::kv_page_bytes<V4>: 584 bytes per slot, rounded up to 576-byte units.
  return (584*page+575)/576*576;
}
}  // namespace

const std::string& DeepseekV41FusedKernels::find(const std::string& stem,bool pdl_suffix) const {
  std::lock_guard lock(mutex_);
  const auto key=stem+(pdl_suffix?"#pdl":"");
  if(auto it=found_.find(key);it!=found_.end())return it->second;
  std::string match;
  const auto consider=[&](const std::string& name) {
    const auto candidate=kernels_->find_jit_module(name);
    if(candidate.empty())return;
    if(!match.empty())
      throw std::runtime_error("ambiguous V4.1 fused kernel package modules for "+stem);
    match=candidate;
  };
  if(pdl_suffix) {consider(stem+"_true");consider(stem+"_false");}
  else consider(stem);
  return found_.emplace(key,std::move(match)).first->second;
}
const std::string& DeepseekV41FusedKernels::require(const std::string& stem,bool pdl_suffix) const {
  const auto& name=find(stem,pdl_suffix);
  if(name.empty())throw std::runtime_error("package "+kernels_->manifest().manifest_id()+
      " has no V4.1 fused kernel module "+stem);
  return name;
}

namespace {
std::string q_stem(std::int64_t head,std::int64_t rope) {
  return "dpsk_v4_main_q_norm_rope_bf16_t_"+std::to_string(head)+"_"+std::to_string(rope)+"_false";
}
std::string wo_a_stem(std::int64_t groups,std::int64_t max_tokens) {
  return "fused_rope_wo_a_g"+std::to_string(groups)+"_m"+std::to_string(max_tokens);
}
std::string compress_stem(std::int64_t ratio,std::int64_t head,std::int64_t rope,std::int64_t page) {
  return std::string(ratio==1?"dpsk_v4_c1_decode_":"dpsk_v4_c2_")+std::to_string(head)+"_"+
      std::to_string(rope)+"_"+std::to_string(page)+"_"+DeepseekV41FusedKernels::kLayout;
}
std::string index_k_stem(std::int64_t head,std::int64_t rope,std::int64_t page,std::int64_t ratio) {
  return "dpsk_v4_index_k_rope_pack_"+std::to_string(head)+"_"+std::to_string(rope)+"_"+
      std::to_string(page)+"_"+std::to_string(ratio);
}
}  // namespace

bool DeepseekV41FusedKernels::has_q_rope(std::int64_t head,std::int64_t rope) const {
  return !find(q_stem(head,rope),true).empty();
}
void DeepseekV41FusedKernels::q_rope_out(const at::Tensor& q,at::Tensor out,
    const at::Tensor& freqs,const at::Tensor& positions) const {
  // FusedQNormRopeKernel requires contiguous heads and features in [B,H,D].
  device_tensor(*kernels_,q,"q");device_tensor(*kernels_,out,"q_out");
  if(q.dim()!=3 || q.scalar_type()!=at::kBFloat16 || q.stride(2)!=1 || q.stride(1)!=q.size(2) ||
     out.scalar_type()!=at::kBFloat16 || out.sizes()!=q.sizes() || out.stride(2)!=1 || out.stride(1)!=q.size(2))
    throw std::invalid_argument("invalid V4.1 fused Q RoPE tensors");
  freqs_table(*kernels_,freqs,freqs.size(1));
  index_vector(*kernels_,positions,q.size(0),true,"positions");
  if(!q.size(0))return;
  const auto& op=require(q_stem(q.size(2),freqs.size(1)),true);
  tvm_ffi_call(kernels_->tvm_function(op,"forward"),q.device(),q,out,freqs,positions,0.0f);
}

bool DeepseekV41FusedKernels::has_rope_wo_a(std::int64_t groups,std::int64_t rank) const {
  return rank==kWoARank && !find(wo_a_stem(groups,16),false).empty() &&
      !find(wo_a_stem(groups,32),false).empty();
}
at::Tensor DeepseekV41FusedKernels::rope_wo_a(const at::Tensor& x,const at::Tensor& weight,
    const at::Tensor& freqs,const at::Tensor& positions) const {
  device_tensor(*kernels_,x,"x");device_tensor(*kernels_,weight,"wo_a");
  const auto tokens=x.size(0);
  if(x.dim()!=3 || x.scalar_type()!=at::kBFloat16 || x.stride(2)!=1 || x.stride(1)!=x.size(2) ||
     x.stride(0)<x.size(1)*x.size(2) || weight.dim()!=3 || weight.scalar_type()!=at::kBFloat16 ||
     !weight.is_contiguous() || weight.size(0)!=x.size(1) || weight.size(1)!=kWoARank ||
     weight.size(2)!=x.size(2) ||
     tokens<1 || tokens>kWoAMaxTokens)
    throw std::invalid_argument("invalid V4.1 fused WO-A input (1..32 rows of [T,G,K], weight [G,R,K])");
  freqs_table(*kernels_,freqs,freqs.size(1));
  index_vector(*kernels_,positions,tokens,true,"positions");
  const auto groups=weight.size(0),n_out=groups*weight.size(1);
  const auto& op=require(wo_a_stem(groups,tokens<=16?16:32),false);
  auto y=at::empty({tokens,n_out},x.options());
  tvm_ffi_call(kernels_->tvm_function(op,"run"),x.device(),x,weight,freqs,positions,nullptr,nullptr,y);
  return y;
}

bool DeepseekV41FusedKernels::has_low_ratio_compress(std::int64_t ratio,std::int64_t head,
    std::int64_t rope,std::int64_t page) const {
  return (ratio==1 || ratio==2) && !find(compress_stem(ratio,head,rope,page),true).empty();
}
namespace {
void compress_common(const PackageKernels& k,const at::Tensor& norm,const at::Tensor& freqs,
    const at::Tensor& cache,std::int64_t head,std::int64_t page) {
  device_tensor(k,norm,"norm_weight");device_tensor(k,cache,"k_cache");
  if(norm.dim()!=1 || norm.size(0)!=head || norm.scalar_type()!=at::kBFloat16 || !norm.is_contiguous())
    throw std::invalid_argument("V4.1 fused compressor requires a contiguous BF16 norm weight");
  if(cache.dim()!=2 || cache.size(1)!=page_bytes_v4(page) || !cache.is_contiguous() ||
     (cache.scalar_type()!=at::kByte && cache.scalar_type()!=at::kFloat8_e4m3fn))
    throw std::invalid_argument("V4.1 fused compressor cache does not have the V4 layout for page size "+
        std::to_string(page));
  freqs_table(k,freqs,freqs.size(1));
}
}  // namespace
at::Tensor DeepseekV41FusedKernels::c1_decode_norm_rope_store(const at::Tensor& kv_input,
    const at::Tensor& norm_weight,const at::Tensor& positions,const at::Tensor& out_loc,
    double eps,const at::Tensor& freqs,at::Tensor k_cache,std::int64_t page_size) const {
  device_tensor(*kernels_,kv_input,"kv_input");
  if(kv_input.dim()!=2 || kv_input.scalar_type()!=at::kBFloat16 || !kv_input.is_contiguous() ||
     !std::isfinite(eps) || eps<=0)
    throw std::invalid_argument("V4.1 c1 compressor takes the contiguous BF16 wkv projection");
  const auto n=kv_input.size(0),head=kv_input.size(1);
  compress_common(*kernels_,norm_weight,freqs,k_cache,head,page_size);
  index_vector(*kernels_,positions,n,true,"positions");
  index_vector(*kernels_,out_loc,n,true,"out_loc");
  auto out=at::empty_like(kv_input);
  if(!n)return out;
  const auto& op=require(compress_stem(1,head,freqs.size(1),page_size),true);
  tvm_ffi_call(kernels_->tvm_function(op,"decode_fusion"),kv_input.device(),
      kv_input,out,norm_weight,freqs,positions,out_loc,k_cache,static_cast<float>(eps));
  return out;
}
namespace {
void c2_inputs(const PackageKernels& k,const at::Tensor& kv_input,const at::Tensor& kv_state,
    const at::Tensor& positions,const at::Tensor& req,const at::Tensor& raw,double eps,
    std::int64_t ring) {
  device_tensor(k,kv_input,"kv_input");device_tensor(k,kv_state,"kv_state");
  if(kv_input.dim()!=2 || kv_input.scalar_type()!=at::kFloat || !kv_input.is_contiguous() ||
     kv_input.size(1)%2 || kv_state.dim()!=2 || kv_state.scalar_type()!=at::kFloat ||
     !kv_state.is_contiguous() || kv_state.size(1)!=kv_input.size(1) || ring<=0 ||
     !std::isfinite(eps) || eps<=0)
    throw std::invalid_argument("V4.1 c2 compressor takes FP32 | kv | score | rows and a matching state ring");
  const auto n=kv_input.size(0);
  index_vector(k,positions,n,true,"positions");
  index_vector(k,req,n,false,"req");
  index_vector(k,raw,n,true,"raw_out_loc");
}
}  // namespace
at::Tensor DeepseekV41FusedKernels::c2_decode_norm_rope_store(const at::Tensor& kv_input,
    at::Tensor kv_state,const at::Tensor& norm_weight,const at::Tensor& positions,
    const at::Tensor& req,const at::Tensor& raw_out_loc,double eps,const at::Tensor& freqs,
    at::Tensor k_cache,std::int64_t page_size,std::int64_t ring_size,std::int64_t draft_len) const {
  c2_inputs(*kernels_,kv_input,kv_state,positions,req,raw_out_loc,eps,ring_size);
  const auto n=kv_input.size(0),head=kv_input.size(1)/2;
  compress_common(*kernels_,norm_weight,freqs,k_cache,head,page_size);
  if(draft_len<1 || (draft_len>1 && (n%draft_len || ring_size<=draft_len)))
    throw std::invalid_argument("invalid V4.1 c2 verify draft length");
  auto out=at::empty({n,head},kv_input.options().dtype(at::kBFloat16));
  if(!n)return out;
  const auto& op=require(compress_stem(2,head,freqs.size(1),page_size),true);
  tvm_ffi_call(kernels_->tvm_function(op,"decode_fusion"),kv_input.device(),
      kv_input,kv_state,out,norm_weight,positions,req,raw_out_loc,static_cast<float>(eps),
      freqs,k_cache,ring_size,draft_len);
  return out;
}
at::Tensor DeepseekV41FusedKernels::c2_prefill_norm_rope_store(const at::Tensor& kv_input,
    at::Tensor kv_state,const at::Tensor& norm_weight,const at::Tensor& positions,
    const at::Tensor& req,const at::Tensor& raw_out_loc,double eps,const at::Tensor& freqs,
    at::Tensor k_cache,const at::Tensor& extend_start_loc,const at::Tensor& extend_seq_lens,
    std::int64_t page_size,std::int64_t ring_size) const {
  c2_inputs(*kernels_,kv_input,kv_state,positions,req,raw_out_loc,eps,ring_size);
  const auto n=kv_input.size(0),head=kv_input.size(1)/2;
  compress_common(*kernels_,norm_weight,freqs,k_cache,head,page_size);
  for(const auto* t:{&extend_start_loc,&extend_seq_lens}) {
    device_tensor(*kernels_,*t,"extend offsets");
    if(t->dim()!=1 || t->scalar_type()!=at::kInt || !t->is_contiguous() ||
       t->size(0)!=extend_start_loc.size(0))
      throw std::invalid_argument("V4.1 c2 prefill takes int32 [num_reqs] extend offsets");
  }
  // Only odd-position rows are written; other rows remain uninitialized.
  auto out=at::empty({n,head},kv_input.options().dtype(at::kBFloat16));
  if(!n)return out;
  const auto& op=require(compress_stem(2,head,freqs.size(1),page_size),true);
  tvm_ffi_call(kernels_->tvm_function(op,"prefill_fusion"),kv_input.device(),
      kv_input,kv_state,out,norm_weight,positions,req,raw_out_loc,static_cast<float>(eps),
      freqs,k_cache,ring_size,extend_start_loc,extend_seq_lens);
  return out;
}

bool DeepseekV41FusedKernels::has_index_k(std::int64_t head,std::int64_t rope,
    std::int64_t page,std::int64_t ratio) const {
  return !find(index_k_stem(head,rope,page,ratio),true).empty();
}
void DeepseekV41FusedKernels::index_k_norm_rope_pack_store(const at::Tensor& input,
    const at::Tensor& norm_weight,double eps,const at::Tensor& freqs,const at::Tensor& positions,
    const at::Tensor& loc,at::Tensor cache,std::int64_t ratio) const {
  // An index-K slot holds head_dim/2 payload bytes and head_dim/32 scales.
  device_tensor(*kernels_,input,"index input");device_tensor(*kernels_,norm_weight,"k_norm");
  device_tensor(*kernels_,cache,"index cache");
  if(input.dim()!=2 || input.scalar_type()!=at::kBFloat16 || !input.is_contiguous() ||
     norm_weight.dim()!=1 || norm_weight.size(0)!=input.size(1) ||
     norm_weight.scalar_type()!=at::kBFloat16 || !norm_weight.is_contiguous() ||
     cache.dim()!=2 || cache.scalar_type()!=at::kByte || !cache.is_contiguous() ||
     !std::isfinite(eps) || eps<=0 || ratio<=0 || (ratio&(ratio-1)))
    throw std::invalid_argument("invalid V4.1 fused index-K store inputs");
  const auto head=input.size(1),slot=head/2+head/32;
  if(cache.size(1)%slot)throw std::invalid_argument("V4.1 index cache rows are not whole slots");
  freqs_table(*kernels_,freqs,freqs.size(1));
  index_vector(*kernels_,positions,input.size(0),true,"positions");
  index_vector(*kernels_,loc,input.size(0),false,"loc");
  if(!input.size(0))return;
  const auto& op=require(index_k_stem(head,freqs.size(1),cache.size(1)/slot,ratio),true);
  tvm_ffi_call(kernels_->tvm_function(op,"index_k"),input.device(),
      input,norm_weight,freqs,positions,loc,cache,static_cast<float>(eps));
}
}  // namespace qvac_grid
