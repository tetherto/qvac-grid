#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_indexer.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include "qvac_grid/model_executor/pool_configurator.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <tvm/ffi/function.h>
#include <algorithm>
#include <cmath>
namespace qvac_grid {
at::Tensor deepseek_v41_rope_fake_quant(const PackageKernels& kernels,
    const at::Tensor& input,const at::Tensor& freqs,std::int64_t rope,bool compressed) {
  const auto block=compressed?16:32;
  if(input.dim()<2 || !input.is_cuda() || input.get_device()!=kernels.device_index() ||
     input.scalar_type()!=at::kBFloat16 || input.size(-1)%block || rope<0 || rope%2 || rope>input.size(-1) ||
     freqs.device()!=input.device() || freqs.scalar_type()!=at::kFloat ||
     freqs.sizes()!=at::IntArrayRef({input.size(0),rope}))
    throw std::invalid_argument("invalid V4.1 FP4 RoPE inputs");
  auto x=input.contiguous(),f=freqs.contiguous(),out=at::empty_like(x);
  if(!x.numel()) return out;
  c10::cuda::CUDAGuard guard(x.device());
  const auto d=x.size(-1),rows=x.numel()/d;
  TritonLaunchArgs a;
  a.pointer(x).pointer(f).pointer(f).pointer(out).integer(d).integer(d).integer(rope).integer(rows/x.size(0)).integer(f.size(0))
    .constexpr_int(d).constexpr_int(rope).constexpr_int(block).constexpr_float(6*std::pow(2.0,-126))
    .constexpr_bool(false).constexpr_bool(compressed).constexpr_bool(false);
  kernels.launch_triton("_rope_tail_fake_quant_fp4_kernel",a,
      "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(rows),1,1},reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
  return out;
}
DeepseekV41Indexer::DeepseekV41Indexer(DeepseekV41Parameters& p,const json::Value& raw,
    const PackageKernels& kernels,std::int64_t layer,bool fused_prefill):kernels_(&kernels) {
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  if(layer<0 || layer>=c.at("num_hidden_layers").integer()) throw std::invalid_argument("V4.1 indexer layer out of range");
  const auto base="model.layers."+std::to_string(layer)+".self_attn.indexer";
  heads_=c.at("index_n_heads").integer(); dim_=c.at("index_head_dim").integer();
  if (fused_prefill) {
    const auto& spec = kernels.data("fused_indexer_prefill");
    if (spec.at("heads").integer() != heads_ || spec.at("head_dim").integer() != dim_)
      throw std::invalid_argument("no fused indexer prefill specialization for the checkpoint head shape");
    fused_kernel_ = spec.at("kernel").string();
    tile_rows_ = spec.at("tile_rows").integer();
    tile_keys_ = spec.at("tile_keys").integer();
    if (tile_rows_ <= 0 || tile_keys_ <= 0 || fused_kernel_.empty())
      throw std::invalid_argument("invalid fused indexer prefill package specification");
  }
  rope_=c.at("qk_rope_head_dim").integer(); eps_=c.at("rms_norm_eps").number();
  query_=&p.linear(base+".wq_b"); weights_=&p.linear(base+".weights_proj");
  for(const auto& source:c.at("kv_source_layer_ids").array()) if(source.integer()==layer) {
    key_weight_=p.tensor(base+".wk.weight"); key_norm_=p.tensor(base+".k_norm.weight");
  }
}
at::Tensor DeepseekV41Indexer::small_linear(const at::Tensor& x,const at::Tensor& weight) const {
  if(x.dim()!=2 || weight.dim()!=2 || x.size(1)!=weight.size(1) ||
     x.scalar_type()!=at::kBFloat16 || weight.scalar_type()!=at::kBFloat16 ||
     !x.is_cuda() || x.device()!=weight.device()) throw std::invalid_argument("invalid V4.1 small linear input");
  // Manifest selectors describe the supported shapes and policy cap.
  const KernelArtifactRecord* found=nullptr;
  for(const auto& r:kernels_->package()->manifest().artifacts()) {
    auto match=[&](const char* k,const std::string& v) {auto i=r.selectors.find(k);return i!=r.selectors.end()&&i->second==v;};
    if(match("operation_family","tiny_gemm") && match("out_dtype","BFloat16") &&
       match("n",std::to_string(weight.size(0))) && match("k",std::to_string(weight.size(1)))) {
      if(x.size(0)<1 || x.size(0)>std::stoll(r.selectors.at("consumer_max_m")))return at::linear(x,weight);
      const auto shape=std::make_pair(weight.size(0),weight.size(1));
      auto& gemm=tiny_gemms_[shape];
      if(!gemm)gemm=std::make_unique<TinyGemm>(*kernels_,shape.first,shape.second,at::kBFloat16);
      return gemm->forward(x.contiguous(),weight.contiguous());
    }
    if(match("operation_family","small_gemm_bf16") && match("n",std::to_string(weight.size(0))) &&
       match("k",std::to_string(weight.size(1)))) {
      if(found) throw std::runtime_error("ambiguous small GEMM package specialization");
      found=&r;
    }
  }
  if(!found) throw std::runtime_error("missing V4.1 small-GEMM package policy N="+
      std::to_string(weight.size(0))+" K="+std::to_string(weight.size(1)));
  if(x.size(0)<1 || x.size(0)>std::stoll(found->selectors.at("max_m"))) return at::linear(x,weight);
  auto out=at::empty({x.size(0),weight.size(0)},x.options());
  tvm_bridge::DlView xv(x),wv(weight),ov(out);
  tvm_bridge::StreamScope stream(x.device());
  tvm::ffi::Function::InvokeExternC(nullptr,kernels_->tvm_function(found->operation,"run"),xv.view(),wv.view(),ov.view());
  return out;
}
at::Tensor DeepseekV41Indexer::queries(const at::Tensor& q,const at::Tensor& f) const {
  auto x=query_->forward(q).view({q.size(0),heads_,dim_});
  return x;  // RoPE and FP8 quantization fuse with the head-weight scale below.
}
at::Tensor DeepseekV41Indexer::key_projection(const at::Tensor& latent) const {
  if(!key_weight_.defined()) throw std::invalid_argument("V4.1 indexer reader has no key projection");
  return small_linear(latent,key_weight_);
}
at::Tensor DeepseekV41Indexer::query_projection(const at::Tensor& q) const {
  return query_->forward(q).view({q.size(0),heads_,dim_});
}
double DeepseekV41Indexer::head_weight_scale() const {
  return std::pow(static_cast<double>(dim_),-0.5)*std::pow(static_cast<double>(heads_),-0.5);
}
at::Tensor DeepseekV41Indexer::index_keys(const at::Tensor& latent,const at::Tensor& f) const {
  if(!key_weight_.defined()) throw std::invalid_argument("V4.1 indexer reader has no key projection");
  auto x=small_linear(latent,key_weight_);
  at::Tensor normalized;
  if((dim_==128 || dim_==512) && x.is_contiguous()) {
    normalized=at::empty_like(x);
    if(x.numel()) {
      TritonLaunchArgs a;
      a.pointer(x).pointer(key_norm_).pointer(normalized).constexpr_int(dim_).constexpr_float(eps_).constexpr_int(dim_);
      kernels_->launch_triton("_rmsnorm_fp32_kernel",a,
        "{'num_warps': 4, 'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(x.size(0)),1,1},reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
    }
  } else {
    auto fp=x.to(at::kFloat);
    normalized=(key_norm_.to(at::kFloat)*(fp*at::rsqrt(fp.square().mean(-1,true)+eps_))).to(x.scalar_type());
  }
  return deepseek_v41_rope_fake_quant(*kernels_,normalized,f,rope_);
}
void DeepseekV41Indexer::store_index_keys(const at::Tensor& latent,const at::Tensor& freqs,
    const at::Tensor& pos,const at::Tensor& loc,const at::Tensor& cache,std::int64_t ratio) const {
  if(!key_weight_.defined())throw std::invalid_argument("indexer reader has no key projection");
  auto projected=small_linear(latent,key_weight_).contiguous();
  const auto page=cache.size(1)/low_ratio_index_bytes_per_token(dim_);
  if(!projected.size(0))return;
  TritonLaunchArgs a;
  a.pointer(projected).integer(projected.stride(0)).pointer(pos).pointer(key_norm_).float32(eps_)
    .pointer(freqs).integer(freqs.stride(0)).pointer(cache).pointer(loc).integer(page)
    .constexpr_int(dim_).constexpr_int(rope_).constexpr_int(ratio).constexpr_int(dim_)
    .constexpr_int(4).constexpr_int(cache.stride(0)).constexpr_float(448.)
    .constexpr_bool(false).constexpr_bool(false).constexpr_bool(false).constexpr_int(16).constexpr_int(16);
  kernels_->launch_triton("_grid_pin_values_index_k",a,"{'num_warps': 1, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>(pos.numel()),1,1},reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
}
at::Tensor DeepseekV41Indexer::head_weights_raw(const at::Tensor& x) const {
  return small_linear(x,weights_->parameter("weight")->data);
}
at::Tensor DeepseekV41Indexer::head_weights(const at::Tensor& x) const {
  return head_weights_raw(x)*(std::pow(static_cast<double>(dim_),-0.5)*std::pow(static_cast<double>(heads_),-0.5));
}
namespace {
constexpr const char* kIndexReduceOptions =
    "{'num_warps': 4, 'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}";
constexpr const char* kCandidateOptions = "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
std::uint32_t blocks_of(std::int64_t n,std::int64_t block) {
  return static_cast<std::uint32_t>((n+block-1)/block);
}
CUstream current_stream() {
  return reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream());
}
// triton.next_power_of_2.
std::int64_t next_power_of_2(std::int64_t value) {
  std::int64_t power=1;
  while(power<value)power<<=1;
  return power;
}
}  // namespace
at::Tensor DeepseekV41Indexer::scores(const at::Tensor& q,const at::Tensor& k,const at::Tensor& weights,
    bool retain_bf16) const {
  // Width one uses Torch's distinct head reduction order.
  if (!fused_kernel_.empty() && k.size(0) > 1) {
    const auto rows = q.size(0), width = k.size(0);
    if (!q.is_cuda() || q.get_device() != kernels_->device_index() ||
        k.device() != q.device() || weights.device() != q.device() ||
        q.scalar_type() != at::kBFloat16 || k.scalar_type() != at::kBFloat16 ||
        weights.scalar_type() != at::kBFloat16 ||
        q.sizes() != at::IntArrayRef({rows, heads_, dim_}) ||
        weights.sizes() != at::IntArrayRef({rows, heads_}) ||
        k.sizes() != at::IntArrayRef({width, dim_}) ||
        !q.is_contiguous() || !k.is_contiguous() || !weights.is_contiguous())
      throw std::invalid_argument("fused indexer prefill requires contiguous BF16 query, key and weight tensors");
    c10::cuda::CUDAGuard guard(q.device());
    auto out = at::empty({rows, width}, q.options().dtype(retain_bf16 ? at::kBFloat16 : at::kFloat));
    if (rows) {
      TritonLaunchArgs args;
      args.pointer(q).pointer(k).pointer(weights).pointer(out).integer(rows).integer(width)
          .constexpr_int(dim_).constexpr_int(tile_rows_).constexpr_int(tile_keys_);
      kernels_->launch_triton(fused_kernel_, args,
          "{'num_warps': 8, 'enable_fp_fusion': False, 'debug': False, 'instrumentation_mode': ''}",
          {blocks_of(rows, tile_rows_), blocks_of(width, tile_keys_), 1}, current_stream());
    }
    return out;
  }
  // Scores: einsum, then reduce_head_scores.
  return reduce_head_scores(at::einsum("bhd,nd->bhn",{q,k}), weights, retain_bf16);
}
at::Tensor DeepseekV41Indexer::reduce_head_scores(const at::Tensor& s, const at::Tensor& weights,
    bool retain_bf16) const {
  const auto dtype = retain_bf16 && s.scalar_type() == at::kBFloat16 &&
      weights.scalar_type() == at::kBFloat16 ? at::kBFloat16 : at::kFloat;
  const auto rows=s.size(0),heads=s.size(1),width=s.size(2);
  // The fused epilogue keeps Torch's CUDA 32-head accumulation order; width 1
  // and head-contiguous layouts use Torch's other reduction orders.
  if(!s.is_cuda() || s.scalar_type()!=at::kBFloat16 || weights.scalar_type()!=at::kBFloat16 ||
     heads!=32 || width<=1 || s.stride(1)<=s.stride(2))
    return (at::relu(s)*weights.unsqueeze(-1)).sum(1).to(dtype);
  auto out=at::empty({rows,width},s.options().dtype(dtype));
  if(rows) {
    c10::cuda::CUDAGuard guard(s.device());
    TritonLaunchArgs a;
    a.pointer(s).pointer(weights).pointer(out).integer(width).integer(s.stride(0)).integer(s.stride(1))
        .constexpr_int(s.stride(2)).constexpr_int(weights.stride(0)).constexpr_int(weights.stride(1))
        .constexpr_int(256);
    kernels_->launch_triton("_reduce_32_heads",a,kIndexReduceOptions,
        {static_cast<std::uint32_t>(rows),blocks_of(width,256),1},current_stream());
  }
  return out;
}
bool DeepseekV41Indexer::can_use_candidate_scores(const at::Tensor& q,const at::Tensor& k,
    const at::Tensor& weights,std::int64_t candidate_width,std::int64_t lc) {
  return candidate_width>0 && candidate_width*2<=lc && q.is_cuda() &&
      q.scalar_type()==at::kBFloat16 && k.scalar_type()==at::kBFloat16 &&
      weights.scalar_type()==at::kBFloat16 && q.size(1)>0 && q.size(1)<=64 && q.size(2)==128;
}
at::Tensor DeepseekV41Indexer::candidate_scores(const at::Tensor& q,const at::Tensor& k,
    const at::Tensor& weights,const at::Tensor& blocks,const at::Tensor& lens,std::int64_t block_size, bool retain_bf16) const {
  // Per-head scores of each row's candidate columns, the Torch epilogue, then
  // -inf outside the candidates.
  const auto rows=q.size(0),heads=q.size(1),dim=q.size(2),width=blocks.size(1)*block_size;
  if(q.scalar_type()!=at::kBFloat16 || k.scalar_type()!=at::kBFloat16 || weights.scalar_type()!=at::kBFloat16 ||
     blocks.size(0)!=rows || lens.size(0)!=rows || k.size(1)!=dim)
    throw std::invalid_argument("invalid V4.1 candidate-score operands");
  auto per_head=at::empty({rows,heads,width},q.options());
  c10::cuda::CUDAGuard guard(q.device());
  if(rows && width) {
    TritonLaunchArgs a;
    a.pointer(q).pointer(k).pointer(blocks).pointer(lens).pointer(per_head)
        .integer(k.size(0)).integer(width)
        .constexpr_int(q.stride(0)).constexpr_int(q.stride(1)).constexpr_int(q.stride(2))
        .constexpr_int(k.stride(0)).constexpr_int(k.stride(1))
        .constexpr_int(blocks.stride(0)).constexpr_int(blocks.stride(1))
        .constexpr_int(heads).constexpr_int(dim).constexpr_int(block_size)
        .constexpr_int(std::max<std::int64_t>(16,next_power_of_2(heads)))
        .constexpr_int(next_power_of_2(dim)).constexpr_int(64);
    kernels_->launch_triton("_candidate_matmul",a,kCandidateOptions,
        {static_cast<std::uint32_t>(rows),blocks_of(width,64),1},current_stream());
  }
  auto scores=reduce_head_scores(per_head, weights, retain_bf16);
  if(rows && width) {
    TritonLaunchArgs a;
    a.pointer(scores).pointer(blocks).pointer(lens).integer(k.size(0)).integer(width)
        .constexpr_int(blocks.stride(0)).constexpr_int(blocks.stride(1)).constexpr_int(block_size)
        .constexpr_int(256);
    kernels_->launch_triton("_mask_scores",a,kCandidateOptions,
        {static_cast<std::uint32_t>(rows),blocks_of(width,256),1},current_stream());
  }
  return scores;
}
}  // namespace qvac_grid
