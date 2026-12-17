#include "qvac_grid/models/glm5_next/glm5_next_linear_attention.h"
#include "qvac_grid/models/glm5_next/glm5_next_weight_loader.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <cmath>

namespace qvac_grid {
namespace {
bool can_fuse(const QuantizationConfig* quant,const std::string& prefix,
              const std::vector<std::string>& names) {
  if(!quant) return true;
  const auto name=quant->get_name();
  if(name!="fp8" && name!="mxfp8" && name!="modelopt_fp8" && name!="modelopt_fp4" && name!="modelopt_mixed" && name!="quark") return false;
  ReplicatedLinear probe(1,1,LinearOptions{.bias=false});
  for(const auto& fused:names) {
    for(const auto& source:glm5_next_packed_modules_mapping().at(fused)) {
      auto method=quant->get_quant_method(probe,prefix+"."+source);
      if(!method || method->name()!="UnquantizedLinearMethod") return false;
    }
    if(fused=="fused_qkvbfg_a_proj") {
      auto method=quant->get_quant_method(probe,prefix+".qkv_proj");
      if(!method || method->name()!="UnquantizedLinearMethod") return false;
    }
  }
  return true;
}
}
Glm5NextLinearAttention::Glm5NextLinearAttention(ModelWeights& weights,
    const Glm5NextConfig& config,const QuantizationConfig* quant,std::string prefix,
    std::int64_t layer_id,std::size_t pool_layer,const PackageKernels* kernels,
    const AutotuneTable* tuning,at::Device device,LinearParallelGroup group,at::ScalarType dtype,LinearAttnBackends backends)
    : kernels_(kernels),tuning_(tuning),params_dtype_(dtype),layer_id_(layer_id),pool_layer_(pool_layer) {
  config.validate_tensor_parallel_size(group.world_size);
  const auto& linear=config.text_config().object().at("linear_attn_config").object();
  global_heads_=linear.at("num_heads").integer();
  heads_=global_heads_/group.world_size;
  dim_=linear.at("head_dim").integer();
  conv_width_=linear.at("short_conv_kernel_size").integer();
  if(conv_width_<2 || conv_width_>4 || dim_>256)
    throw std::invalid_argument("GLM KDA requires convolution width 2..4 and head_dim<=256");
  eps_=config.text_config().object().at("rms_norm_eps").number();
  if(const auto it=linear.find("gate_lower_bound");it!=linear.end() && !it->second.is_null())
    lower_bound_=it->second.number();
  if (backends.prefill == "flashinfer") {
    if (!kernels || !lower_bound_)
      throw std::invalid_argument("GLM FlashInfer KDA requires kernels and safe gates");
    prefill_ = std::make_shared<FlashInferKDAPrefill>(*kernels, *lower_bound_);
  }
  const auto hidden=config.integer("hidden_size"), projection=global_heads_*dim_;
  LinearOptions opts{.bias=false,.params_dtype=dtype,.quant_config=quant,
      .prefix=prefix,.device=device,.tp_group=group,.kernels=kernels,.tuning=tuning};
  const auto options=[&](const char* suffix,bool quantized=true) {
    auto result=opts;result.prefix=prefix+"."+suffix;
    if(!quantized) result.quant_config=nullptr;
    return result;
  };
  fuse_all_=can_fuse(quant,prefix,{"fused_qkvbfg_a_proj","fused_fg_b_proj"});
  fuse_bfg_=!fuse_all_ && can_fuse(quant,prefix,{"fused_bfg_a_proj","fused_fg_b_proj"});
  if(fuse_all_ || fuse_bfg_) {
    const auto* name=fuse_all_?"fused_qkvbfg_a_proj":"fused_bfg_a_proj";
    std::vector<std::int64_t> sizes=fuse_all_ ?
        std::vector<std::int64_t>{projection,projection,projection,global_heads_} :
        std::vector<std::int64_t>{global_heads_};
    fused_a_=std::make_unique<MergedColumnParallelRepeatedLinear>(hidden,sizes,
        std::vector<std::int64_t>{dim_,dim_},options(name,false));
    fused_b_=std::make_unique<ColumnParallelBatchedLinear>(2,dim_,projection,
        dtype,group,device);
    weights.add(*fused_a_,prefix+"."+name);
    weights.add(*fused_b_,prefix+".fused_fg_b_proj");
  }
  if(!fuse_all_) {
    qkv_=std::make_unique<QKVParallelLinear>(hidden,dim_,global_heads_,global_heads_,options("qkv_proj"));
    weights.add(*qkv_,prefix+".qkv_proj");
  }
  if(!fuse_all_ && !fuse_bfg_) {
    auto rep=options("f_a_proj");rep.tp_group={};
    fa_=std::make_unique<ReplicatedLinear>(hidden,dim_,rep);
    rep.prefix=prefix+".g_a_proj";ga_=std::make_unique<ReplicatedLinear>(hidden,dim_,rep);
    fb_=std::make_unique<ColumnParallelLinear>(dim_,projection,options("f_b_proj"));
    gb_=std::make_unique<ColumnParallelLinear>(dim_,projection,options("g_b_proj"));
    beta_=std::make_unique<ColumnParallelLinear>(hidden,global_heads_,options("b_proj"));
    weights.add(*fa_,prefix+".f_a_proj");weights.add(*ga_,prefix+".g_a_proj");
    weights.add(*fb_,prefix+".f_b_proj");weights.add(*gb_,prefix+".g_b_proj");
    weights.add(*beta_,prefix+".b_proj");
  }
  auto conv_opts=options("qkv_conv1d",false);conv_opts.params_dtype=at::kFloat;
  conv_=std::make_unique<MergedColumnParallelLinear>(conv_width_,
      std::vector<std::int64_t>{projection,projection,projection},conv_opts);
  conv_->param("weight").data=conv_->param("weight").data.unsqueeze(1);
  weights.add(*conv_,prefix+".qkv_conv1d");
  auto fp32=at::TensorOptions().device(device).dtype(at::kFloat);
  a_log_=at::empty({1,1,heads_,1},fp32);dt_bias_=at::empty({heads_*dim_},fp32);
  weights.add(prefix+".A_log",a_log_,[group](Parameter& p,const at::Tensor& source,const LoadedShardId&) {
    p.data.copy_(source.narrow(2,group.rank_in_group*p.data.size(2),p.data.size(2)));
  });
  weights.add(prefix+".dt_bias",dt_bias_,[group](Parameter& p,const at::Tensor& source,const LoadedShardId&) {
    p.data.copy_(source.narrow(0,group.rank_in_group*p.data.numel(),p.data.numel()));
  });
  // Without a kernel package only input_projections() runs (forward()
  // rejects execution); the gated norm still owns its checkpoint weight.
  if(kernels) {
    o_norm_=std::make_unique<FusedRMSNormGated>(weights,prefix+".o_norm.weight",dim_,eps_,"sigmoid",*kernels,device,dtype);
  } else {
    o_norm_weight_=at::ones({dim_},at::TensorOptions().device(device).dtype(dtype));
    weights.add(prefix+".o_norm.weight",o_norm_weight_);
  }
  out_=std::make_unique<RowParallelLinear>(projection,hidden,options("o_proj"),true,false);
  weights.add(*out_,prefix+".o_proj");
  // glm5_next.py only offers fusion for safe-gate KDA.
  if (kernels && lower_bound_)
    fused_decode_=std::make_unique<KDAFusedDecode>(*kernels,heads_,dim_,conv_width_,lower_bound_);
  weights.post_load_weights.push_back([this] {
    if (o_norm_) o_norm_weight_fp32_=o_norm_->weight().to(at::kFloat);
    if (fused_decode_)
      fused_decode_->prepare(conv_->param("weight").data.squeeze(1),a_log_,o_norm_->weight());
  });
}

KDAStateDescriptor Glm5NextLinearAttention::state_descriptor() const {
  return {3*heads_*dim_,conv_width_-1,heads_,dim_,dim_,params_dtype_,at::kFloat};
}
Glm5NextKDAProjections Glm5NextLinearAttention::input_projections(const at::Tensor& hidden) const {
  if(fuse_all_ || fuse_bfg_) {
    auto fused=fused_a_->forward(hidden);
    auto qkv=fuse_all_?fused.narrow(-1,0,3*heads_*dim_):qkv_->forward(hidden);
    const auto start=fuse_all_?3*heads_*dim_:0;
    auto beta=fused.narrow(-1,start,heads_);
    auto fg=fused.narrow(-1,start+heads_,2*dim_).view({-1,2,dim_}).transpose(0,1);
    auto projected=fused_b_->forward(fg);
    return {qkv,beta,projected[0],projected[1]};
  }
  return {qkv_->forward(hidden),beta_->forward(hidden),fb_->forward(fa_->forward(hidden)),
          gb_->forward(ga_->forward(hidden))};
}

at::Tensor Glm5NextLinearAttention::forward(const at::Tensor& hidden,ForwardBatch& forward,
    const GatedDeltaBatch& batch,MambaStatePool& pool,const KDATrackMetadata* track,
    const KDAPrefillGraphMetadata* graph) const {
  if(is_idle(forward.forward_mode)) return hidden;
  if(!kernels_) throw std::logic_error("GLM KDA execution requires a verified kernel package");
  auto p=input_projections(hidden);
  auto conv_weight=conv_->param("weight").data.squeeze(1);
  KDAForwardArgs args(conv_weight,a_log_,dt_bias_,
      p.forget_gate,p.beta,pool,pool_layer_,batch,lower_bound_,track);
  if (is_decode(forward.forward_mode)) {
    args.fused_decode=fused_decode_.get();
    args.output_norm_gate=p.output_gate;
    args.output_norm_eps=eps_;
  } else if (batch.target_verify) {
    args.output_norm_gate=p.output_gate;
    args.output_norm_weight=o_norm_weight_fp32_;
    args.output_norm_eps=eps_;
  }
  RadixAttention radix(heads_,dim_,std::pow(static_cast<double>(dim_),-0.5),heads_,layer_id_);
  auto core=graph ? graph->forward(*kernels_,*tuning_,p.qkv,conv_weight,
      pool.kda_convolution_state(pool_layer_),pool.kda_temporal_state(pool_layer_),
      p.forget_gate,p.beta,a_log_,dt_bias_,lower_bound_,prefill_.get()) :
      radix.forward(p.qkv,{},{},forward,false,&args);
  // glm5_next.py: o_norm(core_attn_out, g_proj_states.unflatten(-1, (-1, head_dim))).
  auto normed=args.output_norm_consumed ? core :
      o_norm_->forward(core.contiguous().view({-1,heads_,dim_}),
          p.output_gate.unflatten(-1,{-1,dim_}));
  return out_->forward(normed.view({hidden.size(0),heads_*dim_}));
}
}  // namespace qvac_grid
