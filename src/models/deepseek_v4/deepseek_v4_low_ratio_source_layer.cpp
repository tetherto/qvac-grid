#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_source_layer.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/kernels/tvm_ffi_bridge.h"
#include <tvm/ffi/function.h>
#include <algorithm>
namespace qvac_grid {
DeepseekV41SourceLayer::DeepseekV41SourceLayer(DeepseekV41Parameters& p,const json::Value& raw,
    const PackageKernels& kernels,DeepseekV41KvPool& pool,std::int64_t layer,
    std::int64_t page,at::Tensor freqs,bool dump_rank):fused_kernels_(kernels),kernels_(&kernels),pool_(&pool),layer_(layer),page_(page),
    freqs_(std::move(freqs)),indexer_(p,raw,kernels,layer),cache_(kernels) {
  dump_rank_=dump_rank;
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  if(pool.source_layer_of(layer)!=layer)throw std::invalid_argument("V4.1 cache writer requires a source layer");
  ratio_=c.at("compress_ratios").array().at(layer).integer();rope_=c.at("qk_rope_head_dim").integer();
  if(page<=0 || page%ratio_ || freqs_.dim()!=2 || freqs_.size(1)!=rope_ || freqs_.scalar_type()!=at::kFloat)
    throw std::invalid_argument("invalid V4.1 source layer geometry");
  freqs_=freqs_.contiguous();
  const auto base="model.layers."+std::to_string(layer)+".self_attn.compressor";
  const auto wkv=p.tensor(base+".wkv.weight");
  bool fused_family=false;
  for(const auto& record:kernels.package()->manifest().artifacts()) {
    const auto& s=record.selectors;
    if(!s.contains("operation_family") || s.at("operation_family")!="dsv4_low_ratio_compress")continue;
    fused_family=true;
    if(s.at("ratio")==std::to_string(ratio_) && s.at("head_dim")==std::to_string(c.at("head_dim").integer()) &&
       s.at("rope_dim")==std::to_string(rope_) && s.at("page_size")==std::to_string(page_/ratio_) && s.at("layout")=="V4") {
      if(!fused_compress_.empty())throw std::runtime_error("ambiguous low-ratio compressor specialization");
      fused_compress_=record.operation;
    }
  }
  if(fused_family && fused_compress_.empty())
    throw std::runtime_error("missing low-ratio compressor specialization for ratio="+std::to_string(ratio_)+
        " head="+std::to_string(c.at("head_dim").integer())+" rope="+std::to_string(rope_)+" page="+std::to_string(page_/ratio_));
  // JIT cache packages without dsv4_low_ratio_compress selectors declare
  // fused c1/c2 compression and index-K store together.
  if(fused_compress_.empty()) {
  const auto& index=pool.indexer_buffer(layer);
  const auto index_dim=indexer_.head_dim(),index_slot=index_dim/2+index_dim/32;
  const bool compress=fused_kernels_.has_low_ratio_compress(ratio_,wkv.size(0),rope_,page/ratio_);
  const bool index_k=pool.fp4_index() && index_slot>0 && index.size(1)%index_slot==0 &&
      fused_kernels_.has_index_k(index_dim,rope_,index.size(1)/index_slot,ratio_);
  if(compress!=index_k)
    throw std::runtime_error("package "+kernels.manifest().manifest_id()+" ships only part of the fused V4.1 "
        "ratio-"+std::to_string(ratio_)+" compressor (c1/c2 and index-K store go together)");
  fused_=compress;
  }
  // FP4 index keys are written only by the fused compressor's index-K store.
  if(pool.fp4_index() && !fused_)
    throw std::runtime_error("package "+kernels.manifest().manifest_id()+" declares FP4 index keys "
        "(kernel_dispatch dsv41_indexer) but no fused V4.1 ratio-"+std::to_string(ratio_)+
        " compressor and index-K store");
  compressor_=std::make_unique<DeepseekV41Compressor>(kernels,wkv,
      ratio_==2?p.tensor(base+".wgate.weight"):at::Tensor{},p.tensor(base+".norm.weight"),ratio_,
      c.at("rms_norm_eps").number(),fused_ || !fused_compress_.empty());
}
void DeepseekV41SourceLayer::forward_fused(const at::Tensor& x,const at::Tensor& req,const at::Tensor& pos,
    const at::Tensor& raw,const at::Tensor& out,bool decode,std::int64_t draft_len,
    const at::Tensor& extend_start,const at::Tensor& extend_lengths) const {
  const auto& cache=pool_->compressed_buffer(layer_);
  const auto norm=compressor_->norm_weight();const auto eps=compressor_->epsilon();
  at::Tensor latent;
  if(ratio_==1) {
    // At ratio 1 the compressed slot is the raw slot; 0 marks a padded row.
    latent=fused_kernels_.c1_decode_norm_rope_store(compressor_->project(x).first,norm,pos,raw,eps,
        freqs_,cache,page_);
  } else {
    auto kv_score=compressor_->project_fused(x);
    const auto& state=pool_->pair_state(layer_);
    const auto ring=pool_->pair_ring_size();
    if(decode || draft_len>1) {
      latent=fused_kernels_.c2_decode_norm_rope_store(kv_score,state,norm,pos,req,raw,eps,freqs_,cache,
          page_/ratio_,ring,decode?1:draft_len);
    } else {
      if(!extend_start.defined() || !extend_lengths.defined())
        throw std::invalid_argument("fused V4.1 c2 extend requires per-request row offsets");
      latent=fused_kernels_.c2_prefill_norm_rope_store(kv_score,state,norm,pos,req,raw,eps,freqs_,cache,
          extend_start,extend_lengths,page_/ratio_,ring);
    }
  }
  if(dump_rank_ && debug_tensor_dump_enabled())
    debug_tensor_dump("model.layers."+std::to_string(layer_)+".self_attn.compressor.latent",latent);
  // The kernel skips incomplete groups (-1) and padding (0).
  fused_kernels_.index_k_norm_rope_pack_store(indexer_.key_projection(latent),indexer_.key_norm_weight(),
      indexer_.key_norm_eps(),freqs_,pos,out,pool_->indexer_buffer(layer_),ratio_);
}
void DeepseekV41SourceLayer::forward(const at::Tensor& x,const at::Tensor& req,const at::Tensor& pos,
    const at::Tensor& raw,const at::Tensor& out,bool decode,std::int64_t draft_len,
    const at::Tensor& extend_start,const at::Tensor& extend_lengths) const {
  if(x.dim()!=2 || pos.dim()!=1 || pos.numel()!=x.size(0))throw std::invalid_argument("invalid V4.1 source layer rows");
  for(const auto* t:{&req,&pos,&raw,&out})if(t->device()!=x.device() || t->scalar_type()!=at::kLong ||
      t->dim()!=1 || t->numel()!=x.size(0) || !t->is_contiguous())throw std::invalid_argument("invalid V4.1 source metadata");
  if(!x.size(0))return;
  // Uniform verify is request-major; ragged verify/extend uses offsets.
  if(fused_ && (ratio_==1 || decode || draft_len>1 || extend_start.defined()))
    return forward_fused(x,req,pos,raw,out,decode,ratio_==1?1:std::max<std::int64_t>(draft_len,1),
        extend_start,extend_lengths);
  if(pool_->fp4_index())
    throw std::logic_error("V4.1 FP4 index keys need the fused compressor path (per-request extend offsets)");
  const auto dump=[&](const std::string& suffix,const at::Tensor& value) {
    if(dump_rank_ && debug_tensor_dump_enabled())
      debug_tensor_dump("model.layers."+std::to_string(layer_)+".self_attn."+suffix,value);
  };
  // The projection layout is fixed together with fused-write support at load
  // time. Static verify is request-major; ragged/extend uses request offsets.
  if(!fused_compress_.empty() && (ratio_==1 || decode || draft_len>1 || extend_start.defined())) {
    auto projected=ratio_==1?compressor_->project(x).first:compressor_->project_fused(x);
    auto latent=at::empty({x.size(0),compressor_->norm_weight().numel()},x.options());
    tvm_bridge::DlView pv(projected),lv(latent),nv(compressor_->norm_weight()),fv(freqs_),
        posv(pos),rv(raw),qv(req),cv(pool_->compressed_buffer(layer_));
    tvm_bridge::StreamScope stream(x.device());
    if(ratio_==1) {
      tvm::ffi::Function::InvokeExternC(nullptr,kernels_->tvm_function(fused_compress_,"decode_fusion"),
          pv.view(),lv.view(),nv.view(),fv.view(),posv.view(),rv.view(),cv.view(),compressor_->epsilon());
    } else {
      tvm_bridge::DlView sv(pool_->pair_state(layer_));
      if(extend_start.defined()) {
        tvm_bridge::DlView startv(extend_start),lengthv(extend_lengths);
        tvm::ffi::Function::InvokeExternC(nullptr,kernels_->tvm_function(fused_compress_,"prefill_fusion"),
            pv.view(),sv.view(),lv.view(),nv.view(),posv.view(),qv.view(),rv.view(),compressor_->epsilon(),
            fv.view(),cv.view(),pool_->pair_ring_size(),startv.view(),lengthv.view());
      } else {
        tvm::ffi::Function::InvokeExternC(nullptr,kernels_->tvm_function(fused_compress_,"decode_fusion"),
            pv.view(),sv.view(),lv.view(),nv.view(),posv.view(),qv.view(),rv.view(),compressor_->epsilon(),
            fv.view(),cv.view(),pool_->pair_ring_size(),decode?std::int64_t{1}:draft_len);
      }
    }
    dump("compressor.latent",latent);
    indexer_.store_index_keys(latent,freqs_,pos,out,pool_->indexer_buffer(layer_),ratio_);
    return;
  }
  auto [kv,score]=compressor_->project(x);
  dump("compressor.project_kv",kv);
  dump("compressor.project_score",score);
  at::Tensor pooled=kv,group_pos=pos,slots=out;
  if(ratio_==2) {
    if(decode) {
      auto pair=cache_.decode_pair(kv,score,pos,raw,out,req,pool_->pair_state(layer_),pool_->pair_ring_size());
      pooled=pair.pooled;group_pos=pair.positions;slots=pair.locations;
    } else {
      auto [pk,ps]=cache_.extend_partners(kv,score,req,pos,raw==0,pool_->pair_state(layer_),pool_->pair_ring_size());
      pooled=DeepseekV41Compressor::pool_pairs(at::stack({pk,kv},1),at::stack({ps,score},1));
      group_pos=at::where(at::remainder(pos,2)==1,pos-1,pos);slots=out.clamp_min(0);
    }
  } else if(decode)slots=out.clamp_min(0);
  auto latent=compressor_->finish(pooled),freqs=freqs_.index_select(0,group_pos);
  dump("compressor.latent",latent);
  // Index-K consumes the normalized, unrotated latent. The compressed cache
  // then gets its independently FP4-rounded latent in Hopper's V4 layout.
  indexer_.store_index_keys(latent,freqs_,pos,out,pool_->indexer_buffer(layer_),ratio_);
  latent=deepseek_v41_rope_fake_quant(*kernels_,latent,freqs,rope_,true);
  cache_.store_compressed(latent,pool_->compressed_buffer(layer_),slots,page_/ratio_);
}
}  // namespace qvac_grid
