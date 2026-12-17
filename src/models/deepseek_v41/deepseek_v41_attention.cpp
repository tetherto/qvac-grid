#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/layers/rotary_embedding.h"
#include "qvac_grid/layers/attention/attention_head_padding.h"
#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/mxfp8_quantize.h"
#include <c10/cuda/CUDAGuard.h>
#include <iostream>
#include <c10/cuda/CUDACachingAllocator.h>
namespace qvac_grid {
DeepseekV41DraftAttentionStreamPolicy deepseek_v41_parse_draft_attention_stream_policy(
    std::string_view payload,std::string_view upstream,bool separate_qkv) {
  if(!separate_qkv)return {};
  const auto p=json::parse(payload);
  if(p.at("format_version").integer()!=1 || p.at("upstream_commit").string()!=upstream ||
     p.at("backend").string()!="dspark_separate_qkv")
    throw std::invalid_argument("unsupported draft attention stream package policy");
  DeepseekV41DraftAttentionStreamPolicy policy{p.at("capture_max_rows").integer()};
  if(!policy.enabled())throw std::invalid_argument("invalid draft attention stream row limit");
  return policy;
}
at::Tensor deepseek_v41_precompute_freqs(const DeepseekV4ModelConfig& c,
    std::int64_t layer, const at::Device& device) {
  const bool compressed=c.compress_ratios.at(layer)!=0;
  if(compressed && c.rope_scaling_original_max_position_embeddings<=0)
    throw std::invalid_argument("V4.1 compressed RoPE requires original_max_position_embeddings");
  auto scaling=c.rope_scaling.is_null() ? json::Value::Object{} : c.rope_scaling.object();
  scaling["rope_type"]=json::Value(std::string("complex"));
  scaling["factor"]=json::Value(c.rope_scaling_factor);
  scaling["beta_fast"]=json::Value(c.rope_scaling_beta_fast);
  scaling["beta_slow"]=json::Value(c.rope_scaling_beta_slow);
  scaling["original_max_position_embeddings"]=json::Value(
      compressed ? c.rope_scaling_original_max_position_embeddings : std::int64_t{0});
  return get_rope({.head_size=c.qk_rope_head_dim,.rotary_dim=c.qk_rope_head_dim,
      .max_position=c.max_position_embeddings,
      .base=compressed ? c.compress_rope_theta : c.rope_theta,
      .is_neox_style=false,
      .rope_scaling=json::Value(std::move(scaling)),
      .device=device})->cos_sin_cache;
}

at::Tensor deepseek_v41_wo_a_token_major(const at::Tensor& output,
    const at::Tensor& wo_a,std::int64_t groups,std::int64_t rank) {
  if(output.dim()!=3 || groups<=0 || rank<=0 || output.size(1)*output.size(2)%groups ||
     wo_a.dim()!=2 || wo_a.size(0)!=groups*rank || wo_a.size(1)*groups!=output.size(1)*output.size(2) ||
     output.scalar_type()!=wo_a.scalar_type())
    throw std::invalid_argument("invalid V4.1 wo_a operands");
  const auto tokens=output.size(0),width=wo_a.size(1);
  auto absorbed=at::empty({tokens,groups,rank},output.options());
  // The einsum's batched GEMM (o as [G, T, D], wo_a as [G, D, R]) with a
  // strided [G, T, R] destination: the reduction is unchanged and the
  // einsum's [G, T, R] -> [T, G, R] output copy disappears.
  auto destination=absorbed.transpose(0,1);
  at::bmm_out(destination,output.reshape({tokens,groups,width}).transpose(0,1),
      wo_a.view({groups,rank,width}).transpose(1,2));
  return absorbed;
}

DeepseekV41MqaProjections::DeepseekV41MqaProjections(
    DeepseekV41Parameters& p,const json::Value& raw,DeepseekAotOps& ops,
    std::int64_t layer,LinearParallelGroup tp,at::Tensor freqs,bool separate_qkv):ops_(&ops),freqs_(std::move(freqs)) {
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  const auto n=[&](const char* key){return c.at(key).integer();};
  if(layer<0 || layer>=n("num_hidden_layers") || tp.world_size<=0 ||
     tp.rank_in_group<0 || tp.rank_in_group>=tp.world_size ||
     n("num_attention_heads")%tp.world_size || n("o_groups")%tp.world_size ||
     c.at("q_head_norm").boolean())
    throw std::invalid_argument("unsupported V4.1 MQA projection configuration");
  const auto base="model.layers."+std::to_string(layer)+".self_attn";
  dump_prefix_=base; dump_rank_=tp.rank_in_group==0;
  hidden_=n("hidden_size"); dim_=n("head_dim"); rope_=n("qk_rope_head_dim");
  heads_=n("num_attention_heads")/tp.world_size; groups_=n("o_groups")/tp.world_size;
  rank_=n("o_lora_rank"); eps_=c.at("rms_norm_eps").number();
  if(separate_qkv) {wqa_=&p.linear(base+".wq_a");wkv_=&p.linear(base+".wkv");}
  else wqkv_=&p.linear(base+".wqkv_a");
  wq_=&p.linear(base+".wq_b"); wo_=&p.linear(base+".wo_b");
  q_norm_=p.tensor(base+".q_norm.weight"); kv_norm_=p.tensor(base+".kv_norm.weight");
  wo_a_=p.tensor(base+".wo_a.weight");
  sink_=p.tensor(base+".attn_sink").narrow(0,tp.rank_in_group*heads_,heads_).contiguous();
  padded_sink_=AttentionHeadPadding::sink(sink_,(heads_+63)/64*64);
  if(heads_<=0 || groups_<=0 || heads_%groups_ || dim_<=0 || rope_<=0 || rope_>dim_ ||
     freqs_.dim()!=2 || freqs_.size(1)!=rope_ || freqs_.scalar_type()!=at::kFloat ||
     freqs_.device()!=q_norm_.device() || !freqs_.is_contiguous() ||
     wo_a_.scalar_type()!=at::kBFloat16 ||
     wo_a_.sizes()!=at::IntArrayRef({groups_*rank_,heads_*dim_/groups_}))
    throw std::invalid_argument("invalid V4.1 MQA projection parameters");
  // The package selects fused modules available for this geometry.
  fused_=std::make_unique<DeepseekV41FusedKernels>(ops.kernels());
  fused_q_rope_=fused_->has_q_rope(dim_,rope_);
  fused_wo_a_=fused_->has_rope_wo_a(groups_,rank_);
  if(ops.kernels().runtime_compile_enabled() && (heads_&(heads_-1))==0 && (rope_&(rope_-1))==0) {
    triton_inv_rope_=true;
    // Resolve both position dtypes before any graph capture.
    auto x=triton_key_tensor(at::kBFloat16,{1,heads_,dim_}).narrow(2,dim_-rope_,rope_);
    for(auto dtype:{at::kLong,at::kInt}) {
      auto pos=triton_key_tensor(dtype,{1},false);
      for(bool inverse:{true,false}) rope_tail_triton(x,pos,inverse);
    }
  }
}
namespace {
constexpr char kInverseRope[]="qvac_grid_triton_kernels.qvac_grid.inverse_rope._inverse_rope_tail";
constexpr const char* kInverseRopeOptions="{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}";
}  // namespace
void DeepseekV41MqaProjections::rope_tail_triton(const at::Tensor& tail,const at::Tensor& positions,
    bool inverse) const {
  TritonLaunchArgs args;
  args.pointer(tail).pointer(freqs_).pointer(positions,true,false)
      .constexpr_int(tail.stride(0)).constexpr_int(tail.stride(1))
      .constexpr_int(heads_).constexpr_int(rope_).constexpr_bool(inverse);
  if(!tail.is_cuda()) {  // startup: key tensors only
    ops_->kernels().prepare_triton(kInverseRope,args.key(kInverseRopeOptions));
    return;
  }
  if(!tail.size(0))return;
  ops_->kernels().launch_triton(kInverseRope,args,kInverseRopeOptions,
      {static_cast<std::uint32_t>(tail.size(0)),1,1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(tail.get_device()).stream()));
}
at::Tensor DeepseekV41MqaProjections::project_qkv_a(
    const at::Tensor& input,const at::Tensor& positions) const {
  if(input.dim()!=2 || input.size(1)!=hidden_ || input.scalar_type()!=at::kBFloat16 ||
     input.device()!=q_norm_.device() || positions.dim()!=1 || positions.numel()!=input.size(0))
    throw std::invalid_argument("invalid V4.1 MQA input");
  auto qkv=wqkv_ ? wqkv_->forward(input) : at::cat({wqa_->forward(input),wkv_->forward(input)},1);
  if(dump_rank_ && debug_tensor_dump_enabled()) debug_tensor_dump(dump_prefix_+".wqkv_a",qkv);
  return qkv;
}
void DeepseekV41MqaProjections::compute_q_a(const at::Tensor& qkv,
    DeepseekV4MqaPrepared& result) const {
  result.q_lora=qvac_grid::rms_norm(ops_->kernels(), qkv.narrow(1,0,q_norm_.numel()),q_norm_,eps_);
  result.kv_raw=qkv.narrow(1,q_norm_.numel(),dim_);
}
void DeepseekV41MqaProjections::compute_q_b(const at::Tensor& positions,
    AttentionHeadPadding* padding,DeepseekV4MqaPrepared& result,
    std::int64_t parent_rows,std::int64_t start,bool mega) const {
  if(mega) {
    // MegaAttention RoPEs Q itself and reads the fused layout.
    if(!wq_mega_ || parent_rows>0)throw std::logic_error("V4.1 MegaAttention Q needs enable_mega and every row");
    result.q=wq_mega_->forward(result.q_lora).view({result.q_lora.size(0),heads_,dim_});
    return;
  }
  result.q=wq_->forward(result.q_lora).view({result.q_lora.size(0),heads_,dim_});
  if(dump_rank_ && debug_tensor_dump_enabled()) {
    debug_tensor_dump(dump_prefix_+".q_norm",result.q_lora);
    debug_tensor_dump(dump_prefix_+".wq_b",result.q.flatten(1));
  }
  // Q is written directly into the backend's padded output.
  if(padding) {
    auto output=(parent_rows>0 ? padding->output_rows(result.q,padded_sink_.numel(),parent_rows,start)
                               : padding->output(result.q,padded_sink_.numel())).narrow(1,0,heads_);
    // In place (no head padding): rotate only the RoPE tail, not all of Q.
    if(triton_inv_rope_ && output.data_ptr()==result.q.data_ptr() &&
       output.strides()==result.q.strides())
      rope_tail_triton(output.narrow(2,dim_-rope_,rope_),positions,false);
    else if(fused_q_rope_)fused_->q_rope_out(result.q,output,freqs_,positions);
    else complex_rope_out(ops_->kernels(),result.q,output,freqs_,positions);
    result.q=output;
  } else ops_->rope_inplace(result.q.narrow(2,dim_-rope_,rope_),freqs_,positions,false);
  if(dump_rank_ && debug_tensor_dump_enabled()) debug_tensor_dump(dump_prefix_+".q_rope",result.q);
}
DeepseekV4MqaPrepared DeepseekV41MqaProjections::prepare(
    const at::Tensor& input,const at::Tensor& positions,bool compute_kv,
    AttentionHeadPadding* padding,std::int64_t parent_rows,std::int64_t start,bool mega) const {
  DeepseekV4MqaPrepared result;
  compute_q_a(project_qkv_a(input,positions),result);
  compute_q_b(positions,padding,result,parent_rows,start,mega);
  if(compute_kv) {
    result.kv=qvac_grid::rms_norm(ops_->kernels(), result.kv_raw,kv_norm_,eps_);
    ops_->rope_inplace(result.kv.narrow(1,dim_-rope_,rope_).unsqueeze(1),freqs_,positions,false);
  }
  return result;
}
at::Tensor DeepseekV41MqaProjections::project_kv(const at::Tensor& input) const {
  if(!wkv_)throw std::logic_error("independent KV projection requires a DSpark attention module");
  return wkv_->forward(input);
}
DeepseekV4MqaPrepared DeepseekV41MqaProjections::prepare_split(
    const at::Tensor& input,const at::Tensor& positions,
    const std::function<void(const at::Tensor&)>& store_kv,
    std::optional<c10::cuda::CUDAStream> kv_stream) const {
  if(!wqa_ || !wkv_ || !store_kv || !input.is_cuda() || input.dim()!=2 || input.size(1)!=hidden_ ||
     input.scalar_type()!=at::kBFloat16 || input.device()!=q_norm_.device() ||
     positions.dim()!=1 || positions.numel()!=input.size(0) || positions.device()!=input.device() ||
     positions.scalar_type()!=at::kLong)
    throw std::invalid_argument("invalid independent draft Q/KV input");
  const auto main=c10::cuda::getCurrentCUDAStream(input.get_device());
  if(kv_stream) {
    if(kv_stream->device_index()!=input.get_device())
      throw std::invalid_argument("draft KV stream is on the wrong device");
    split_input_ready_.record(main);split_input_ready_.block(*kv_stream);
    c10::cuda::CUDACachingAllocator::recordStream(input.storage().data_ptr(),*kv_stream);
    c10::cuda::CUDACachingAllocator::recordStream(positions.storage().data_ptr(),*kv_stream);
    c10::cuda::CUDAStreamGuard guard(*kv_stream);
    store_kv(project_kv(input));
    split_kv_done_.record(*kv_stream);
  } else store_kv(project_kv(input));
  // Issue KV first, then independent Q on main, then join the cache store
  // before attention.
  DeepseekV4MqaPrepared result;
  auto q_raw=wqa_->forward(input);
  result.q_lora=qvac_grid::rms_norm(ops_->kernels(), q_raw,q_norm_,eps_);
  result.q=wq_->forward(result.q_lora).view({input.size(0),heads_,dim_});
  ops_->rope_inplace(result.q.narrow(2,dim_-rope_,rope_),freqs_,positions,false);
  if(kv_stream)split_kv_done_.block(main);
  return result;
}
namespace {
// FlashMLA MegaAttention layouts (vLLM deepseek_v41 fused_layout.py): Q
// interleaves 16-wide head-dim chunks across heads; O interleaves 32-wide
// chunks across the 8 heads of a wo_a group. fused = standard[perm].
constexpr std::int64_t kMegaQChunk=16,kMegaOChunk=32,kMegaWvGroup=8;
at::Tensor mega_q_permutation(std::int64_t heads,std::int64_t dim) {
  auto h=at::arange(heads,at::kLong).view({heads,1}),d=at::arange(dim,at::kLong).view({1,dim});
  auto fused=at::floor_divide(d,kMegaQChunk)*(heads*kMegaQChunk)+h*kMegaQChunk+at::remainder(d,kMegaQChunk);
  auto perm=at::empty({heads*dim},at::kLong);
  perm.index_put_({fused.reshape(-1)},at::arange(heads*dim,at::kLong));
  return perm;
}
at::Tensor mega_o_permutation(std::int64_t heads,std::int64_t dim) {
  auto h=at::arange(heads,at::kLong).view({-1,1,1});
  auto c=at::arange(dim/kMegaOChunk,at::kLong).view({1,-1,1});
  auto j=at::arange(kMegaOChunk,at::kLong).view({1,1,-1});
  auto fused=(c*heads+h)*kMegaOChunk+j;
  auto perm=at::empty({heads*dim},at::kLong);
  perm.index_put_({fused.reshape(-1)},at::arange(heads*dim,at::kLong));
  return perm;
}
// DeepGEMM's packed MN-major B scales for recipe (1,1,32): int32
// [G, N, K/128] with strides (N*K/128, 1, N); four consecutive K scales per
// word, each 32x32 block scale repeated over its 32 rows.
at::Tensor deepseek_v41_wo_a_sfb(const at::Tensor& blocks,std::int64_t groups) {
  if(blocks.dim()!=2 || blocks.scalar_type()!=at::kByte || blocks.size(0)%groups || blocks.size(1)%4)
    throw std::invalid_argument("wo_a scales must be UE8M0 [G*N/32, K/32]");
  const auto rows=blocks.size(0)/groups,words=blocks.size(1)/4;
  auto packed=blocks.contiguous().view(at::kInt).view({groups,rows,words});
  auto sfb=at::empty({groups,words,rows*32},blocks.options().dtype(at::kInt)).transpose(1,2);
  sfb.view({groups,rows,32,words}).copy_(packed.unsqueeze(2));
  return sfb;
}
}  // namespace
bool DeepseekV41MqaProjections::supports_mega() const {
  // FlashMLA's fused prefill takes 64 heads; wo_a groups are 8 heads wide.
  const auto* wq_method=dynamic_cast<const Fp8LinearMethod*>(&wq_->quant_method());
  const auto* wo_method=dynamic_cast<const Fp8LinearMethod*>(&wo_->quant_method());
  return heads_==64 && dim_==512 && rope_==64 && heads_/groups_==kMegaWvGroup && rank_%128==0 &&
      wq_method && wo_method && wq_method->mxfp8_linear() && wo_method->mxfp8_linear() &&
      wq_->kernels();
}
void DeepseekV41MqaProjections::enable_mega() {
  if(wq_mega_)return;
  if(!supports_mega())throw std::invalid_argument("V4.1 MegaAttention is unsupported for this layer");
  wo_mxfp8_=dynamic_cast<const Fp8LinearMethod&>(wo_->quant_method()).mxfp8_linear();
  const auto device=q_norm_.device();
  // wq_b: rows permuted into the fused Q layout, with per-row scales.
  {
    const auto& w=wq_->param("weight").data;
    const auto& scale=wq_->param("weight_scale_inv").data;
    const auto n=w.size(0),block=(n+scale.size(0)-1)/scale.size(0);
    auto perm=mega_q_permutation(heads_,dim_).to(device);
    auto rows=scale.to(at::kFloat).repeat_interleave(block,0).narrow(0,0,n).index_select(0,perm).contiguous();
    wq_mega_=std::make_unique<FlashinferMxfp8Linear>(
        w.view(at::kByte).index_select(0,perm).view(w.scalar_type()).contiguous(),rows,1,
        *wq_->kernels(),wq_->tuning(),true);
  }
  // wo_a [G * R, 8 * 512] BF16 (exactly the checkpoint's FP8 x power-of-two
  // 32x32 block scales) -> FP8 with recomputed power-of-two 32x32 scales,
  // columns in the fused O layout. The smallest power of two keeping a block
  // within E4M3 never exceeds the checkpoint's, so the values are exact.
  {
    const auto width=wo_a_.size(1),rows=wo_a_.size(0);
    auto perm=mega_o_permutation(kMegaWvGroup,dim_).to(device);
    auto w=wo_a_.index_select(1,perm).to(at::kFloat);
    auto blocks=w.view({rows/32,32,width/32,32});
    auto amax=blocks.abs().amax({1,3},true).clamp_min(1e-30);
    auto scale=at::exp2(at::ceil(at::log2(amax/448.0)));
    wo_a_fp8_=(blocks/scale).to(at::kFloat8_e4m3fn).view({groups_,rank_,width}).contiguous();
    auto e8m0=at::bitwise_right_shift(scale.view({rows/32,width/32}).contiguous().view(at::kInt),23).to(at::kByte);
    wo_a_sfb_=deepseek_v41_wo_a_sfb(e8m0,groups_);
  }
}
at::Tensor DeepseekV41MqaProjections::mega_standard_q(const at::Tensor& q_fused,
    const at::Tensor& positions) const {
  auto perm=mega_q_permutation(heads_,dim_).to(q_fused.device());
  auto q=at::empty({q_fused.size(0),heads_*dim_},q_fused.options());
  q.index_copy_(1,perm,q_fused.reshape({q_fused.size(0),heads_*dim_}));
  q=q.view({q_fused.size(0),heads_,dim_});
  ops_->rope_inplace(q.narrow(2,dim_-rope_,rope_),freqs_,positions,false);
  return q;
}
void DeepseekV41MqaProjections::mega_check(std::int64_t layer,const at::Tensor& out_fp8,
    const at::Tensor& out_sf,const at::Tensor& standard,const at::Tensor& positions) const {
  const auto t=out_fp8.size(0);
  auto expected=standard.clone();
  ops_->rope_inplace(expected.narrow(2,dim_-rope_,rope_),freqs_,positions,true);
  auto exponents=out_sf.contiguous().view(at::kByte).to(at::kFloat).view({t,groups_,-1,1});
  auto values=out_fp8.to(at::kFloat).view({t,groups_,exponents.size(2),-1});
  auto fused=(values*at::exp2(exponents-127.0)).view({t,groups_,-1});
  auto perm=mega_o_permutation(kMegaWvGroup,dim_).to(out_fp8.device());
  auto got=at::empty_like(fused);
  got.index_copy_(2,perm,fused);
  got=got.view({t,heads_,dim_});
  const auto rel=[](const at::Tensor& a,const at::Tensor& b) {
    return ((a.to(at::kFloat)-b.to(at::kFloat)).norm()/b.to(at::kFloat).norm().clamp_min(1e-30)).item<double>();
  };
  const auto attention_error=rel(got,expected);
  const auto rope_error=rel(got.narrow(2,dim_-rope_,rope_),expected.narrow(2,dim_-rope_,rope_));
  const auto nope_error=rel(got.narrow(2,0,dim_-rope_),expected.narrow(2,0,dim_-rope_));
  auto y_mega=project_output_mega(out_fp8,out_sf);
  auto y_standard=project_output(standard.clone(),positions);
  std::cerr<<"mega check layer "<<layer<<" rows "<<t<<" attention "<<attention_error
           <<" nope "<<nope_error<<" rope "<<rope_error<<" output "<<rel(y_mega,y_standard)<<"\n";
}
at::Tensor DeepseekV41MqaProjections::project_output_mega(const at::Tensor& out_fp8,
    const at::Tensor& out_sf) const {
  if(!wq_mega_ || out_fp8.dim()!=3 || out_fp8.size(1)!=groups_ ||
     out_fp8.scalar_type()!=at::kFloat8_e4m3fn)
    throw std::invalid_argument("invalid V4.1 MegaAttention output");
  const auto tokens=out_fp8.size(0);
  auto z=at::empty({tokens,groups_,rank_},out_fp8.options());
  auto sfd=at::empty({(tokens+127)/128*128*(groups_*rank_/32)},out_fp8.options().dtype(at::kByte));
  if(tokens)ops_->kernels().deep_gemm().fp8_bmm_bhr_hdr_fp8out(out_fp8,out_sf,wo_a_fp8_,wo_a_sfb_,z,sfd);
  return wo_mxfp8_->forward(Mxfp8Activation{z.view({tokens,groups_*rank_}),sfd});
}
at::Tensor DeepseekV41MqaProjections::project_output(at::Tensor output,const at::Tensor& positions) const {
  if(output.dim()!=3 || output.size(1)!=heads_ || output.size(2)!=dim_ ||
     output.scalar_type()!=at::kBFloat16 || output.device()!=wo_a_.device())
    throw std::invalid_argument("invalid V4.1 attention output");
  at::Tensor absorbed;
  if(fused_wo_a_ && output.size(0)>0 && output.size(0)<=DeepseekV41FusedKernels::kWoAMaxTokens) {
    // The fused WO-A kernel folds the inverse RoPE in.
    const auto width=heads_*dim_/groups_;
    absorbed=fused_->rope_wo_a(output.reshape({output.size(0),groups_,width}),
        wo_a_.view({groups_,rank_,width}),freqs_,positions);
  } else {
    if(triton_inv_rope_ && output.stride(2)==1 && output.stride(1)==dim_ &&
       output.stride(0)==heads_*dim_ && positions.is_contiguous())
      rope_tail_triton(output.narrow(2,dim_-rope_,rope_),positions,true);
    else ops_->rope_inplace(output.narrow(2,dim_-rope_,rope_),freqs_,positions,true);
    absorbed=deepseek_v41_wo_a_token_major(output,wo_a_,groups_,rank_);
  }
  if(dump_rank_ && debug_tensor_dump_enabled()) debug_tensor_dump(dump_prefix_+".wo_b.input",absorbed.flatten(1));
  auto result=wo_->forward(absorbed.flatten(1));
  if(dump_rank_ && debug_tensor_dump_enabled()) debug_tensor_dump(dump_prefix_+".wo_b",result);
  return result;
}
}  // namespace qvac_grid
