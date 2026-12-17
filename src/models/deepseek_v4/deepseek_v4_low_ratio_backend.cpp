#include "qvac_grid/kernels/deep_gemm_aot.h"
#include <c10/cuda/CUDAStream.h>
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_cache_layout.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/pool_configurator.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <limits>
#include <numeric>
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
namespace qvac_grid {
at::Tensor low_ratio_compression_locations(std::int64_t ratio,
    const at::Tensor& causal_lengths,const at::Tensor& raw_locations) {
  return at::floor_divide(raw_locations,ratio).masked_fill(
      at::remainder(causal_lengths,ratio)!=0,-1);
}
std::pair<at::Tensor,at::Tensor> deepseek_v41_causal_swa_metadata(
    DeepseekAotOps& ops,const at::Tensor& table,const at::Tensor& mapping,
    const at::Tensor& requests,const at::Tensor& positions,std::int64_t window) {
  auto causal=(positions+1).to(at::kInt);
  auto indices=at::empty({positions.numel(),(window+63)/64*64},causal.options());
  ops.build_causal_swa_page_indices(table,mapping,requests,causal,indices,window);
  return {std::move(indices),causal.clamp_max(window)};
}
std::int64_t low_ratio_index_key_width(const DSV4LowRatioMetadata& m,std::int64_t ratio) {
  if(ratio<=0 || !m.request_table.defined() || m.request_table.dim()!=2)
    throw std::invalid_argument("low-ratio index width requires a ratio and the request table");
  return (m.decode || m.speculative ? m.request_table.size(1) : m.max_sequence_length)/ratio;
}
void prepare_low_ratio_decode_metadata(DeepseekAotOps& ops,
    DSV4LowRatioMetadata& m,std::int64_t window,std::int64_t topk) {
  if(!m.decode || m.speculative || window<=0 || topk<=0 ||
      m.request_slots.sizes()!=m.positions.sizes() ||
      m.raw_locations.sizes()!=m.positions.sizes())
    throw std::invalid_argument("low-ratio decode metadata requires one live input row per request");
  // One query per request: no repeat_interleave or host extent upload. The
  // raw->full decode upgrade records these operations in the graph.
  m.requests=m.request_slots;
  m.swa_locations=m.full_to_swa.index_select(0,m.raw_locations).to(at::kInt);
  std::tie(m.swa_indices,m.swa_lengths)=deepseek_v41_causal_swa_metadata(
      ops,m.request_table,m.full_to_swa,m.requests,m.positions,window);
  const auto causal=m.positions+1;
  for(int ratio:{1,2}) {
    m.compressed_locations[ratio]=low_ratio_compression_locations(ratio,causal,m.raw_locations);
    m.lengths[ratio]=at::floor_divide(causal,ratio).to(at::kInt);
    m.attention_lengths[ratio]=m.lengths[ratio].clamp(1,topk);
  }
}
void DeepseekV4AttnBackend::refresh_decode_graph_metadata(
    DSV4LowRatioMetadata& captured,const DSV4LowRatioMetadata& live) {
  if(!captured.decode || !live.decode || captured.max_sequence_length!=live.max_sequence_length ||
     captured.positions.sizes()!=live.positions.sizes())
    throw std::invalid_argument("V4.1 decode graph metadata capacity changed");
  captured.requests.copy_(live.requests);
  captured.swa_locations.copy_(live.swa_locations);
  captured.swa_indices.copy_(live.swa_indices);
  captured.swa_lengths.copy_(live.swa_lengths);
  for(int ratio:{1,2}) {
    captured.compressed_locations[ratio].copy_(live.compressed_locations[ratio]);
    captured.lengths[ratio].copy_(live.lengths[ratio]);
    captured.attention_lengths[ratio].copy_(live.attention_lengths[ratio]);
  }
}
DeepseekV41LowRatioStreamPolicy deepseek_v41_parse_low_ratio_stream_policy(
    const json::Value& policy) {
  if(policy.at("format_version").integer()!=1)
    throw std::invalid_argument("unsupported V4.1 low_ratio_stream_policy format_version");
  DeepseekV41LowRatioStreamPolicy parsed{policy.at("decode_max_rows").integer(),
      policy.at("target_verify_max_rows").integer()};
  if(parsed.decode_max_rows<0 || parsed.target_verify_max_rows<0)
    throw std::invalid_argument("V4.1 low_ratio_stream_policy row limits must not be negative");
  return parsed;
}
DeepseekV4AttnBackend::DeepseekV4AttnBackend(DeepseekV41Parameters& p,
    const json::Value& raw,const PackageKernels& kernels,DeepseekAotOps& ops,
    FlashMlaAot& flash,DeepseekV41KvPool& pool,LinearParallelGroup tp,std::int64_t page,
    at::Tensor uncompressed_freqs,at::Tensor compressed_freqs,bool bounded_replay,bool dspark,
    bool fused_indexer_prefill)
    : ops_(&ops), low_(std::make_shared<LowRatioState>(kernels, ops)) {
  auto& s=*low_;
  s.bounded_replay_=bounded_replay;s.dspark_=dspark;
  s.kernels_=&kernels;s.flash_=&flash;s.pool_=&pool;s.page_=page;
  s.freqs_={std::move(uncompressed_freqs),std::move(compressed_freqs)};
  s.dump_rank_=tp.rank_in_group==0;
  auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  auto n=[&](const char* key){return c.at(key).integer();};
  s.window_=n("sliding_window");s.topk_=n("index_topk");s.eps_=c.at("rms_norm_eps").number();
  s.candidate_layer_=n("candidate_source_layer_id");s.candidate_blocks_=n("candidate_topk_blocks");s.candidate_block_size_=n("candidate_block_size");
  if(page<=0 || page%128 || s.window_<=0 || s.topk_<=0 || s.candidate_block_size_!=8)
    throw std::invalid_argument("unsupported V4.1 attention page/window/candidate layout");
  if(page!=DeepseekV4CacheLayout::packaged_defaults().page_size)
    throw std::invalid_argument("V4.1 attention has no packaged fused KV norm/RoPE store for the requested page size");
  const auto count=n("num_hidden_layers");s.sources_.resize(count);s.indexers_.resize(count);
  for(std::int64_t l=0;l<count;++l) {
    s.ratios_.push_back(c.at("compress_ratios").array()[l].integer());
    // Per-rank heads, groups and sink follow attention TP.
    s.projections_.push_back(std::make_unique<DeepseekV41MqaProjections>(p,c,ops,l,p.attention_tp(),s.freqs_[s.ratios_[l]!=0]));
  }
  for(const auto& id:c.at("kv_source_layer_ids").array())s.sources_.at(id.integer())=std::make_unique<DeepseekV41SourceLayer>(p,c,kernels,pool,id.integer(),page,s.freqs_[1],s.dump_rank_);
  for(const auto& id:c.at("index_source_layer_ids").array())s.indexers_.at(id.integer())=std::make_unique<DeepseekV41Indexer>(p,c,kernels,id.integer(),fused_indexer_prefill);
  const auto& files=kernels.manifest().data_files();
  if(std::any_of(files.begin(),files.end(),[](const auto& file){return file.name=="low_ratio_stream_policy";}))
    s.stream_policy_=deepseek_v41_parse_low_ratio_stream_policy(kernels.data("low_ratio_stream_policy"));
  for(std::int64_t l=0;l<count;++l)
    if(s.indexers_[l] && (s.ratios_[l]==1 || s.ratios_[l]==2) && s.first_index_layer_[s.ratios_[l]]<0)
      s.first_index_layer_[s.ratios_[l]]=l;
  s.swapab_=DeepseekV41SwapabAttention::from_package(kernels);
  // MegaAttention needs SM100 FlashMLA's fused prefill and DeepGEMM;
  // QVAC_V41_MEGA_ATTN=0 keeps the BF16 attention output path.
  const char* mega=std::getenv("QVAC_V41_MEGA_ATTN");
  if((!mega || std::string_view(mega)!="0") && flash.has_mega_prefill() &&
     kernels.deep_gemm().arch_major()==10 &&
     std::all_of(s.projections_.begin(),s.projections_.end(),[](const auto& p){return p->supports_mega();})) {
    for(auto& proj:s.projections_)proj->enable_mega();
    for(std::size_t i=0;i<s.freqs_.size();++i) {
      const auto& f=s.freqs_[i];
      s.mega_cos_sin_[i]=f.view({f.size(0),f.size(1)/2,2}).transpose(1,2).reshape({f.size(0),f.size(1)}).contiguous();
    }
    s.mega_=true;
    if(s.dump_rank_)std::cerr<<"V4.1 attention: MegaAttention sparse prefill\n";
  }
  if(deepseek_v41_indexer_policy(kernels).deep_gemm)
    s.deep_gemm_=std::make_unique<DeepseekV41DeepGemmIndexer>(kernels,ops,s.cache_,s.topk_,
        s.candidate_blocks_,s.candidate_block_size_,page,n("index_n_heads"));
  if(!c.at("kv_source_layer_ids").array().empty()) {
    s.last_source_=c.at("kv_source_layer_ids").array().back().integer();
    if(!s.indexers_[s.last_source_] || (s.candidate_layer_!=-1 && s.candidate_layer_!=s.last_source_))
      throw std::invalid_argument("V4.1 late-layer source must publish its index and candidates");
    for(std::int64_t l=s.last_source_+1;l<count;++l)
      if(s.ratios_[l]!=0 && s.ratios_[l]!=1)
        throw std::invalid_argument("V4.1 late layers require compression ratio 0 or 1");
  }
}
void DeepseekV4AttnBackend::write_tail_source(const at::Tensor& input,
    DSV4LowRatioMetadata& m) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto& s=*low_;
  if(s.last_source_<0 || !s.bounded_replay_ || m.decode || m.late_tail)
    throw std::invalid_argument("V4.1 tail source requires bounded replay and full prefill metadata");
  const auto r=s.ratios_[s.last_source_];
  s.sources_[s.last_source_]->forward(input,m.requests,m.positions,m.raw_locations,
      m.compressed_locations[r],false,0,m.compress_extend_start,m.compress_extend_lengths);
}
std::pair<at::Tensor,DSV4LowRatioMetadata> DeepseekV4AttnBackend::prepare_tail(
    const DSV4LowRatioMetadata& full,const at::Tensor& slots,
    const at::Tensor& mapping,const std::vector<bool>& whole) const {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto& s=*low_;
  if(s.last_source_<0 || !s.bounded_replay_ || full.decode || full.late_tail)
    throw std::invalid_argument("V4.1 tail requires bounded replay and full prefill metadata");
  const auto layout=deepseek_v41_late_layer_layout(full.sequence_lengths,
      full.extend_lengths,s.window_,whole);
  auto rows=host_tensor(layout.rows,at::kLong,full.positions.device());
  auto m=prepare(full.positions.index_select(0,rows),slots,
      full.raw_locations.index_select(0,rows),full.request_table,mapping,
      full.sequence_lengths,layout.lengths,false);
  m.late_tail=true;
  auto floor=host_tensor(layout.floors,at::kLong,full.positions.device());
  m.swa_indices.masked_fill_(m.positions.unsqueeze(1)-
      at::arange(m.swa_indices.size(1),m.positions.options()).unsqueeze(0)<floor.unsqueeze(1),-1);
  m.swa_lengths=(m.positions-floor+1).clamp(0,s.window_).to(at::kInt);
  return {rows,std::move(m)};
}
DSV4LowRatioMetadata DeepseekV4AttnBackend::prepare(const at::Tensor& pos,
    const at::Tensor& slots,const at::Tensor& raw,const at::Tensor& table,const at::Tensor& mapping,
    const std::vector<std::int64_t>& lengths,const std::vector<std::int64_t>& extend,bool decode,bool speculative) const {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto& s=*low_;
  if(pos.dim()!=1 || raw.sizes()!=pos.sizes() || pos.scalar_type()!=at::kLong || raw.scalar_type()!=at::kLong ||
     slots.dim()!=1 || slots.numel()!=static_cast<std::int64_t>(lengths.size()) || lengths.empty() || lengths.size()!=extend.size() ||
     table.dim()!=2 || table.scalar_type()!=at::kInt || mapping.dim()!=1 || mapping.scalar_type()!=at::kLong)
    throw std::invalid_argument("invalid V4.1 attention batch metadata");
  for(const auto* t:{&pos,&slots,&raw,&table,&mapping})if(t->device()!=s.freqs_[0].device() || !t->is_contiguous())
    throw std::invalid_argument("invalid V4.1 attention metadata device/stride");
  for(std::size_t r=0;r<lengths.size();++r)if(extend[r]<=0 || lengths[r]<extend[r] || lengths[r]>table.size(1) || (decode && extend[r]!=1))
    throw std::invalid_argument("invalid V4.1 attention sequence extent");
  if(std::accumulate(extend.begin(),extend.end(),std::int64_t{})!=pos.numel())
    throw std::invalid_argument("V4.1 target batch requires exactly its live rows");
  DSV4LowRatioMetadata m;m.decode=decode;m.speculative=speculative;m.positions=pos;m.raw_locations=raw;m.request_table=table;m.request_slots=slots;m.full_to_swa=mapping;
  m.sequence_lengths=lengths;m.extend_lengths=extend;m.max_sequence_length=speculative?table.size(1):*std::max_element(lengths.begin(),lengths.end());
  if(speculative && std::all_of(extend.begin(),extend.end(),[&](auto n){return n==extend.front();}))
    m.compress_draft_len=extend.front();
  else if(!decode) {
    std::vector<std::int32_t> starts(extend.size());
    std::partial_sum(extend.begin(),extend.end()-1,starts.begin()+1);
    m.compress_extend_start=host_tensor(starts,at::kInt,pos.device());
    m.compress_extend_lengths=host_tensor(std::vector<std::int32_t>(extend.begin(),extend.end()),at::kInt,pos.device());
  }
  if(speculative && std::all_of(extend.begin(),extend.end(),[&](auto n){return n==extend.front();}))
    m.requests=at::repeat_interleave(slots.to(at::kLong),extend.front(),0,pos.numel());
  else
    m.requests=at::repeat_interleave(slots.to(at::kLong),host_tensor(extend,at::kLong,pos.device()),0,pos.numel());
  m.swa_locations=mapping.index_select(0,raw).to(at::kInt);
  const auto width=(s.window_+63)/64*64;
  // The causal SWA page indices run newest first. FlashMLA reduction order is
  // observable even when an ascending list names the same tokens.
  if(speculative) {
    std::tie(m.swa_indices,m.swa_lengths)=deepseek_v41_causal_swa_metadata(
        *ops_,table,mapping,m.requests,pos,s.window_);
  } else {
    auto col=at::arange(width,pos.options()).unsqueeze(0);
    auto p=pos.unsqueeze(1)-col;
    auto valid=(p>=0) & (col<s.window_);
    auto full=table.index({m.requests.unsqueeze(1),p.clamp_min(0)}).to(at::kLong);
    m.swa_indices=mapping.index_select(0,full.flatten()).view(full.sizes()).masked_fill(~valid,-1).to(at::kInt);
    m.swa_lengths=(pos+1).clamp_max(s.window_).to(at::kInt);
  }
  m.page_table=at::floor_divide(table.slice(1,0,m.max_sequence_length,s.page_).index_select(0,m.requests),s.page_).contiguous();
  for(int r:{1,2}) {
    m.compressed_locations[r]=low_ratio_compression_locations(r,pos+1,raw);
    m.lengths[r]=at::floor_divide(pos+1,r).to(at::kInt);
    m.attention_lengths[r]=m.lengths[r].clamp(1,s.topk_);
  }
  if(!decode && !speculative)m.sparse_prefill=std::make_unique<DeepseekV41SparsePrefill>(*s.kernels_,*ops_,lengths,extend,pos.to(at::kInt),slots.to(at::kInt),table,mapping,s.window_,s.page_);
  return m;
}
void DeepseekV4AttnBackend::index(std::int64_t l,const at::Tensor& x,const at::Tensor& qa,DSV4LowRatioMetadata& m) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto& s=*low_;
  auto& idx=*s.indexers_.at(l);const auto r=s.ratios_.at(l),rows=x.size(0);
  if(s.deep_gemm_) {
    // The package selects the SM100 indexer with sparse candidate tables.
    const bool publish=l==s.candidate_layer_,consume=s.candidate_layer_>=0 && l>s.candidate_layer_;
    s.deep_gemm_->index(idx,r,l==s.first_index_layer_[r],publish,consume,x,qa,s.freqs_[1],
        s.pool_->indexer_buffer(l),m);
    return;
  }
  const bool publish=l==s.candidate_layer_,consume=s.candidate_layer_>=0 && l>s.candidate_layer_;
  const bool dump=s.dump_rank_ && debug_tensor_dump_enabled();
  const auto max_keys=low_ratio_index_key_width(m,r);
  // Sorted top-k contains every visible key of a request when its keys fit
  // the top-k. On candidate layers the request's blocks must also fit the
  // candidate budget (every visible block is then a candidate); that test
  // takes the ratio-1 key count so publisher and consumers agree whatever
  // their ratios. Such a request's selection is select-all, as the scored
  // path would return.
  const bool candidate=publish || consume;
  const auto whole=[&](std::int64_t length) {
    if(!candidate)return length/r<=s.topk_;
    return length<=s.topk_ &&
        (length+s.candidate_block_size_-1)/s.candidate_block_size_<=s.candidate_blocks_;
  };
  if(!m.decode && !m.speculative && !dump && whole(m.max_sequence_length)) {
    // These indices depend only on the forward's table and can serve every
    // full indexer at this ratio.
    if(!m.selected_all[r]) {
      auto full=deepseek_v41_select_all_indices(m.lengths[r],m.page_table,max_keys,s.page_/r,s.topk_);
      m.selected[r]=std::move(full.slots);
      m.raw_selected[r]=std::move(full.positions);
      m.selected_all[r]=true;
    }
    return;
  }
  m.selected_all[r]=false;
  auto raw_query=idx.queries(qa,{}).contiguous(),raw_weights=idx.head_weights_raw(x).contiguous();
  const auto& freqs=s.freqs_[1];
  at::Tensor q, weights;
  if (m.decode || m.speculative) {
    q=at::empty_like(raw_query,raw_query.options().dtype(at::kFloat8_e4m3fn));
    weights=at::empty_like(raw_weights,raw_weights.options().dtype(at::kFloat));
    if(rows) {
      TritonLaunchArgs a;
      a.pointer(m.positions).pointer(raw_query).integer(raw_query.stride(0)).integer(raw_query.stride(1))
        .pointer(freqs).integer(freqs.stride(0)).constexpr_int(freqs.size(1)/2)
        .pointer(q).integer(q.stride(0)).integer(q.stride(1)).constexpr_int(q.size(2))
        .pointer(raw_weights).integer(raw_weights.stride(0)).float32(std::pow(q.size(2),-0.5))
        .float32(std::pow(q.size(1),-0.5)).pointer(weights).integer(weights.stride(0))
        .constexpr_float(448.).constexpr_bool(false).constexpr_bool(false);
      s.kernels_->launch_triton("_grid_pin_values_index_q",a,"{'num_warps': 1, 'enable_fp_fusion': True, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(rows),static_cast<std::uint32_t>(q.size(1)),1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream().stream()));
    }
  } else {
    q = deepseek_v41_rope_fake_quant(*s.kernels_, raw_query,
        freqs.index_select(0, m.positions), freqs.size(1));
    weights = raw_weights * (std::pow(q.size(2), -.5) * std::pow(q.size(1), -.5));
  }
  auto& gemm=s.kernels_->deep_gemm();
  const auto& cache=s.pool_->indexer_buffer(l);
  const auto page=cache.size(1)/low_ratio_index_bytes_per_token(q.size(2));
  if(dump) {
    const auto prefix="model.layers."+std::to_string(l)+".self_attn.indexer.";
    debug_tensor_dump(prefix+"queries",q);
    debug_tensor_dump(prefix+"head_weights",weights);
  }
  const auto width=(s.topk_+63)/64*64;
  m.selected[r]=at::full({rows,width},-1,x.options().dtype(at::kInt));
  m.raw_selected[r]=at::full({rows,s.topk_},-1,x.options().dtype(at::kInt));
  if(m.decode || m.speculative) {
    if(!max_keys)return;
    auto plan=s.paged_.plan(m.lengths[r]);
    if(consume && !m.candidate_mask.defined())throw std::logic_error("V4.1 candidate source did not execute");
    const auto group = gemm.paged_mqa_query_group(m.compress_draft_len);
    const auto grouped_queries = q.view({rows / group, group, q.size(1), q.size(2)});
    const auto lengths = m.lengths[r].view({rows / group, group});
    const auto requests = m.requests.slice(0, 0, rows, group);
    auto table=at::floor_divide(m.request_table.slice(1,0,max_keys*r,page*r).index_select(0,requests),page*r).to(at::kInt).contiguous();
    auto schedule=gemm.get_paged_mqa_logits_metadata(lengths);
    auto rounded = gemm.fp8_paged_mqa_logits(grouped_queries, cache, weights, lengths,
        table, schedule, max_keys, at::kBFloat16);
    auto scores = s.paged_.upcast_scores(rounded, m.lengths[r], consume ? m.candidate_mask : at::Tensor{});
    if(publish) {
      m.candidates=s.paged_.publish_blocks(scores,m.lengths[r],s.candidate_blocks_);
      m.candidate_mask=DeepseekV41PagedIndexer::block_mask(m.candidates,max_keys);
    }
    auto selected=s.paged_.select(scores,m.lengths[r],m.requests,m.request_table,plan,r,s.topk_,consume);
    m.selected[r].narrow(1,0,s.topk_).copy_(selected);
    return;
  }
  if(publish) {
    const auto blocks=std::min(s.candidate_blocks_,(m.max_sequence_length/r+s.candidate_block_size_-1)/s.candidate_block_size_);
    m.candidates=at::full({rows,blocks},-1,x.options().dtype(at::kInt));
  }
  if(consume && !m.candidates.defined())throw std::logic_error("V4.1 candidate source did not execute");
  // Requests whose keys all fit take select-all rows from one batched call;
  // the rest are scored per request below and overwrite their rows. Their
  // candidate rows stay unpublished: every consumer takes select-all too.
  const bool split=!dump && std::any_of(m.sequence_lengths.begin(),m.sequence_lengths.end(),whole);
  if(split) {
    auto all=deepseek_v41_select_all_indices(m.lengths[r],m.page_table,std::min(max_keys,s.topk_),s.page_/r,s.topk_);
    m.selected[r]=std::move(all.slots);
    m.raw_selected[r]=std::move(all.positions);
  }
  const auto& gather=m.sparse_prefill->compressed(r,m.page_table);
  std::int64_t row=0,key=0;
  for(std::size_t request=0;request<m.sequence_lengths.size();++request) {
    const auto count=m.extend_lengths[request],keys=m.sequence_lengths[request]/r;
    const bool scored=keys && !(split && whole(m.sequence_lengths[request]));
    if(scored && split) {
      m.selected[r].narrow(0,row,count).fill_(-1);
      m.raw_selected[r].narrow(0,row,count).fill_(-1);
    }
    if(scored) {
      auto slots=gather.slots.narrow(0,key,keys).to(at::kLong);
      auto page_indices=at::floor_divide(slots.slice(0,0,keys,page),page).to(at::kInt).view({1,-1}).contiguous();
      auto end=m.lengths[r].narrow(0,row+count-1,1);
      auto [key_bytes,scale_bytes]=ops_->gather_index_k_scale(cache,page_indices,end,keys,keys,page,q.size(2));
      auto key_fp8=key_bytes.view(at::kFloat8_e4m3fn);
      auto key_scales=scale_bytes.view(at::kFloat).reshape({keys});
      auto k=(key_fp8.to(at::kFloat)*key_scales.view({keys,1})).to(at::kBFloat16);
      if(keys>=1024 && keys%64)k=at::constant_pad_nd(k,{0,0,0,64-keys%64},0);
      // A consumer whose candidate columns are at most half its keys scores
      // those columns only (candidate_scores).
      const auto candidate_width=consume?m.candidates.size(1)*s.candidate_block_size_:0;
      const bool candidate_only=consume &&
          DeepseekV41Indexer::can_use_candidate_scores(q,k,weights,candidate_width,keys);
      const auto score_width=candidate_only?candidate_width:k.size(0);
      // A 1 GiB budget bounds the BF16 [rows,heads,width] temporary.
      const auto chunk=std::max<std::int64_t>(1,1LL*1024*1024*1024/(q.size(1)*score_width*2));
      for(std::int64_t begin=0;begin<count;begin+=chunk) {
        const auto n=std::min(chunk,count-begin),offset=row+begin;
        auto lens=m.lengths[r].narrow(0,offset,n);
        if(candidate_only) {
          auto blocks=m.candidates.narrow(0,offset,n);
          // A fresh length vector keeps the kernels' pointer alignment, and so
          // their compiled specialization, independent of the row offset.
          auto columns=idx.candidate_scores(q.narrow(0,offset,n),k,weights.narrow(0,offset,n),
              blocks,lens.clone(),s.candidate_block_size_, /*retain_bf16=*/true);
          auto chosen=deepseek_v41_select_candidate_columns(columns,lens,slots,s.topk_,keys,
              blocks,s.candidate_block_size_);
          m.selected[r].narrow(0,offset,n).narrow(1,0,chosen.slots.size(1)).copy_(chosen.slots);
          m.raw_selected[r].narrow(0,offset,n).narrow(1,0,chosen.positions.size(1)).copy_(chosen.positions);
          continue;
        }
        auto scores=idx.scores(q.narrow(0,offset,n),k,weights.narrow(0,offset,n), /*retain_bf16=*/true).narrow(1,0,keys);
        scores.masked_fill_(at::arange(keys,lens.options()).unsqueeze(0)>=lens.unsqueeze(1),-std::numeric_limits<float>::infinity());
        if(publish) {
          auto blocks=deepseek_v41_candidate_blocks(scores,lens,s.candidate_blocks_,s.candidate_block_size_);
          m.candidates.narrow(0,offset,n).narrow(1,0,blocks.size(1)).copy_(blocks);
        }
        auto chosen=deepseek_v41_select_indices(scores,lens,slots,s.topk_,consume?m.candidates.narrow(0,offset,n):at::Tensor{},s.candidate_block_size_);
        m.selected[r].narrow(0,offset,n).narrow(1,0,chosen.slots.size(1)).copy_(chosen.slots);
        m.raw_selected[r].narrow(0,offset,n).narrow(1,0,chosen.positions.size(1)).copy_(chosen.positions);
      }
    }
    row+=count;key+=keys;
  }
}
at::Tensor DeepseekV4AttnBackend::forward_low_ratio_layer(std::int64_t l,const at::Tensor& x,ForwardBatch& batch) {
  auto core=forward_low_ratio_layer_core(l,x,batch);
  return project_low_ratio_output(l,core,0,core.size(0));
}
at::Tensor DeepseekV4AttnBackend::project_low_ratio_output(std::int64_t l,const at::Tensor& core,
    std::int64_t start,std::int64_t rows) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!metadata)throw std::logic_error("DeepSeek low-ratio attention metadata is missing");
  if(start<0 || rows<0 || start+rows>core.size(0) || core.size(0)!=metadata->positions.size(0))
    throw std::invalid_argument("DeepSeek attention output rows exceed the forward");
  if(core.scalar_type()==at::kFloat8_e4m3fn) {
    // The FP8 wo_a reads the kernel's scale layout over every row; a
    // two-batch child takes its rows of the whole projection.
    auto& s=*low_;
    if(!s.mega_sf_.defined() || s.mega_sf_.size(0)!=core.size(0))
      throw std::logic_error("DeepSeek MegaAttention output has no matching scales");
    if(start==0 && rows==core.size(0))return s.projections_.at(l)->project_output_mega(core,s.mega_sf_);
    if(!s.mega_projected_.defined())s.mega_projected_=s.projections_.at(l)->project_output_mega(core,s.mega_sf_);
    return s.mega_projected_.narrow(0,start,rows);
  }
  const auto output=start==0 && rows==core.size(0) ? core : core.narrow(0,start,rows);
  const auto positions=start==0 && rows==core.size(0) ? metadata->positions : metadata->positions.narrow(0,start,rows);
  return low_->projections_.at(l)->project_output(output,positions);
}
at::Tensor DeepseekV4AttnBackend::forward_low_ratio_layer_core(std::int64_t l,const at::Tensor& x,ForwardBatch& batch) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto& s=*low_;
  auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!metadata)throw std::logic_error("DeepSeek low-ratio attention metadata is missing");
  auto& m=*metadata;
  auto& proj=*s.projections_.at(l);const auto ratio=s.ratios_.at(l);
  // V4.1: every path writes the real heads into the forward's zeroed
  // kernel-width buffer.
  DeepseekV4MqaPrepared q;
  const bool mega=s.mega_ && m.sparse_prefill && !m.late_tail && !debug_tensor_dump_enabled();
  if(s.stream_policy_.allows(m,x.size(0),get_is_capture_mode()) && !debug_tensor_dump_enabled() &&
     !is_idle(batch.forward_mode))
    q=prepare_low_ratio_multi_stream(l,x,m,batch,mega);
  else {
    q=proj.prepare(x,m.positions,false,&m.query_padding,0,0,mega);
    ops_->kv_norm_rope_store(q.kv_raw,proj.kv_norm_weight(),s.freqs_[ratio!=0],m.positions,m.swa_locations,s.pool_->swa_buffer(l),s.eps_);
    forward_low_ratio_sources(l,x,q.q_lora,m.positions,batch);
  }
  return attend_low_ratio(l,q.q,m,batch,mega);
}
at::Tensor DeepseekV4AttnBackend::prepare_low_ratio_rows(std::int64_t l,const at::Tensor& x,
    std::int64_t start,std::int64_t rows) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!metadata)throw std::logic_error("DeepSeek low-ratio attention metadata is missing");
  auto& s=*low_;auto& m=*metadata;
  const auto parent=m.positions.size(0);
  if(start<0 || rows<=0 || start+rows>parent || x.size(0)!=rows || m.late_tail || !m.sparse_prefill)
    throw std::invalid_argument("DeepSeek attention rows exceed the prefill forward");
  auto& proj=*s.projections_.at(l);const auto ratio=s.ratios_.at(l);
  const auto positions=m.positions.narrow(0,start,rows);
  auto q=proj.prepare(x,positions,false,&m.query_padding,parent,start);
  ops_->kv_norm_rope_store(q.kv_raw,proj.kv_norm_weight(),s.freqs_[ratio!=0],positions,
      m.swa_locations.narrow(0,start,rows),s.pool_->swa_buffer(l),s.eps_);
  return q.q_lora;
}
at::Tensor DeepseekV4AttnBackend::forward_low_ratio_layer_prepared(std::int64_t l,const at::Tensor& x,
    const at::Tensor& q_lora,ForwardBatch& batch) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!metadata)throw std::logic_error("DeepSeek low-ratio attention metadata is missing");
  auto& m=*metadata;
  if(x.size(0)!=m.positions.size(0) || q_lora.size(0)!=x.size(0))
    throw std::invalid_argument("DeepSeek prepared attention needs every forward row");
  forward_low_ratio_sources(l,x,q_lora,m.positions,batch);
  return attend_low_ratio(l,m.query_padding.rows(x.size(0)),m,batch);
}
at::Tensor DeepseekV4AttnBackend::attend_low_ratio(std::int64_t l,const at::Tensor& query,
    DSV4LowRatioMetadata& m,ForwardBatch& batch,bool mega) {
  auto& s=*low_;
  auto& proj=*s.projections_.at(l);const auto ratio=s.ratios_.at(l);
  DeepseekV4MqaPrepared q;q.q=query;
  if(ratio && !m.selected[ratio].defined())throw std::logic_error("V4.1 index source did not execute before its consumer");
  if(mega) {
    auto [out,sf]=m.sparse_prefill->forward_mega(*s.flash_,q.q,proj.sink(),s.pool_->swa_buffer(l),
        ratio?s.pool_->compressed_buffer(l):at::Tensor{},ratio,m.page_table,
        ratio?m.raw_selected[ratio]:at::Tensor{},s.mega_cos_sin_[ratio!=0],proj.heads()/8);
    s.mega_sf_=sf;s.mega_projected_=at::Tensor{};
    static const bool check=std::getenv("QVAC_V41_MEGA_CHECK")!=nullptr;
    if(check && s.dump_rank_) {
      RadixAttention layer(q.q.size(1),q.q.size(2),1.0/std::sqrt(q.q.size(2)),1,l);
      auto standard=m.sparse_prefill->forward(*s.flash_,proj.mega_standard_q(q.q,m.positions),
          proj.sink(),s.pool_->swa_buffer(l),ratio?s.pool_->compressed_buffer(l):at::Tensor{},ratio,
          m.page_table,ratio?m.raw_selected[ratio]:at::Tensor{},layer,batch,nullptr,proj.padded_sink());
      proj.mega_check(l,out,sf,standard,m.positions);
    }
    return out;
  }
  RadixAttention layer(q.q.size(1),q.q.size(2),1.0/std::sqrt(q.q.size(2)),1,l);
  at::Tensor output;
  if(m.sparse_prefill && !m.late_tail)output=m.sparse_prefill->forward(*s.flash_,q.q,proj.sink(),s.pool_->swa_buffer(l),ratio?s.pool_->compressed_buffer(l):at::Tensor{},ratio,m.page_table,ratio?m.raw_selected[ratio]:at::Tensor{},layer,batch,
      &m.query_padding,proj.padded_sink());
  else output=deepseek_v41_sparse_decode(*s.flash_,q.q,proj.sink(),s.pool_->swa_buffer(l),m.swa_indices,m.swa_lengths,s.page_,
      ratio?s.pool_->compressed_buffer(l):at::Tensor{},ratio?m.selected[ratio]:at::Tensor{},
      ratio?m.attention_lengths[ratio]:at::Tensor{},ratio,m.schedules[ratio],layer,batch,
      &m.query_padding,proj.padded_sink(),s.swapab_.get());
  return output;
}
void DeepseekV4AttnBackend::set_low_ratio_stream_policy(
    const DeepseekV41LowRatioStreamPolicy& policy) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  if(policy.decode_max_rows<0 || policy.target_verify_max_rows<0)
    throw std::invalid_argument("V4.1 low_ratio_stream_policy row limits must not be negative");
  low_->stream_policy_=policy;
}
DeepseekV4MqaPrepared DeepseekV4AttnBackend::prepare_low_ratio_multi_stream(std::int64_t l,
    const at::Tensor& x,DSV4LowRatioMetadata& m,ForwardBatch& batch,bool mega) {
  // Multi-stream preparation: the compressor needs only x and forks first; the
  // KV store waits for wqkv_a; the indexer waits for q_lora and follows the
  // compressor on the sources stream. Both side streams join before attention,
  // and everything they read (x, the wqkv_a output, q_lora, metadata) outlives
  // the join. Every kernel and input is the serial path's; only overlap
  // differs.
  auto& s=*low_;auto& proj=*s.projections_.at(l);const auto ratio=s.ratios_.at(l);
  const auto device=x.get_device();
  const auto main=c10::cuda::getCurrentCUDAStream(device);
  const auto kv_stream=deepseek_v4_alt_stream(device,0);
  const auto sources_stream=deepseek_v4_alt_stream(device,4);
  const bool compressor=static_cast<bool>(s.sources_.at(l));
  const bool indexer=static_cast<bool>(s.indexers_.at(l));
  if(compressor) {
    s.input_ready_.record(main);s.input_ready_.block(sources_stream);
  }
  const auto qkv=proj.project_qkv_a(x,m.positions);
  if(compressor) {
    c10::cuda::CUDAStreamGuard guard(sources_stream);
    forward_low_ratio_sources(l,x,at::Tensor{},m.positions,batch,true,false);
  }
  s.qkv_ready_.record(main);s.qkv_ready_.block(kv_stream);
  DeepseekV4MqaPrepared q;
  proj.compute_q_a(qkv,q);
  if(indexer) {
    s.q_lora_ready_.record(main);s.q_lora_ready_.block(sources_stream);
  }
  proj.compute_q_b(m.positions,&m.query_padding,q,0,0,mega);
  if(indexer) {
    c10::cuda::CUDAStreamGuard guard(sources_stream);
    forward_low_ratio_sources(l,x,q.q_lora,m.positions,batch,false,true);
  }
  {
    c10::cuda::CUDAStreamGuard guard(kv_stream);
    ops_->kv_norm_rope_store(q.kv_raw,proj.kv_norm_weight(),s.freqs_[ratio!=0],m.positions,m.swa_locations,s.pool_->swa_buffer(l),s.eps_);
    s.kv_done_.record(kv_stream);
  }
  s.kv_done_.block(main);
  if(compressor || indexer) {
    s.sources_done_.record(sources_stream);s.sources_done_.block(main);
  }
  return q;
}
at::Tensor DeepseekV4AttnBackend::forward_low_ratio_layer_prefill_graph(std::int64_t l,
    const at::Tensor& x,const at::Tensor& positions,bool tail) {
  if(!low_)throw std::logic_error("DeepSeek low-ratio backend is not configured");
  auto& s=*low_;
  auto& proj=*s.projections_.at(l);
  // MQALayer under a breakable prefill graph: wqkv_a/q_norm/wq_b/RoPE on the
  // bucket rows into the graph's zeroed kernel-width query buffer.
  auto q=proj.prepare(x,positions,false,&prefill_graph_padding_);
  auto output=at::empty_like(q.q,at::MemoryFormat::Contiguous);
  BreakableCudaGraph::eager({x,q.q,q.q_lora,q.kv_raw,output},
      [this,l,tail](const BreakableCudaGraph::Tensors& in) {
        prefill_graph_attention(l,tail,in);
        return BreakableCudaGraph::Tensors{};
      });
  return proj.project_output(output,positions);
}
void DeepseekV4AttnBackend::prefill_graph_attention(std::int64_t l,bool tail,
    const std::vector<at::Tensor>& in) {
  auto& s=*low_;
  auto metadata=tail?prefill_graph_.tail:prefill_graph_.full;
  if(!metadata || !prefill_graph_.batch || in.size()!=5)
    throw std::logic_error("DeepSeek prefill graph attention has no live metadata");
  auto& m=*metadata;auto& batch=*prefill_graph_.batch;
  const auto n=m.positions.numel();
  const auto& output=in[4];
  if(n<=0 || n>output.size(0))throw std::logic_error("DeepSeek prefill graph live rows exceed the bucket");
  // forward_low_ratio_sources and the attention backend read this forward's
  // (full or late-tail) live metadata.
  forward_metadata=metadata;
  auto& proj=*s.projections_.at(l);const auto ratio=s.ratios_.at(l);
  const auto x=in[0].narrow(0,0,n),q=in[1].narrow(0,0,n),qa=in[2].narrow(0,0,n),kv=in[3].narrow(0,0,n);
  ops_->kv_norm_rope_store(kv,proj.kv_norm_weight(),s.freqs_[ratio!=0],m.positions,m.swa_locations,s.pool_->swa_buffer(l),s.eps_);
  forward_low_ratio_sources(l,x,qa,m.positions,batch);
  if(ratio && !m.selected[ratio].defined())throw std::logic_error("V4.1 index source did not execute before its consumer");
  RadixAttention layer(q.size(1),q.size(2),1.0/std::sqrt(q.size(2)),1,l);
  at::Tensor result;
  if(m.sparse_prefill && !m.late_tail) {
    if(tail)throw std::logic_error("DeepSeek prefill graph tail layer without tail metadata");
    result=m.sparse_prefill->forward(*s.flash_,q,proj.sink(),s.pool_->swa_buffer(l),ratio?s.pool_->compressed_buffer(l):at::Tensor{},ratio,m.page_table,ratio?m.raw_selected[ratio]:at::Tensor{},layer,batch,
        &prefill_graph_padding_,proj.padded_sink());
  } else {
    if(!tail)throw std::logic_error("DeepSeek prefill graph decode-style attention outside the late tail");
    result=deepseek_v41_sparse_decode(*s.flash_,q,proj.sink(),s.pool_->swa_buffer(l),m.swa_indices,m.swa_lengths,s.page_,
        ratio?s.pool_->compressed_buffer(l):at::Tensor{},ratio?m.selected[ratio]:at::Tensor{},
        ratio?m.attention_lengths[ratio]:at::Tensor{},ratio,m.schedules[ratio],layer,batch,
        &prefill_graph_padding_,proj.padded_sink());
  }
  output.narrow(0,0,n).copy_(result);
  if(output.size(0)>n)output.narrow(0,n,output.size(0)-n).zero_();
}
void DeepseekV4AttnBackend::write_tail_source_prefill_graph(const at::Tensor& input) {
  BreakableCudaGraph::eager({input},[this](const BreakableCudaGraph::Tensors& in) {
    auto full=prefill_graph_.full;
    if(!full)throw std::logic_error("DeepSeek prefill graph tail source has no live metadata");
    write_tail_source(in[0].narrow(0,0,full->positions.numel()),*full);
    return BreakableCudaGraph::Tensors{};
  });
}
void DeepseekV4AttnBackend::forward_low_ratio_sources(std::int64_t layer,
    const at::Tensor& x,const at::Tensor& q_lora,const at::Tensor& positions,
    ForwardBatch& batch,bool run_compressor,bool run_indexer) {
  if(is_idle(batch.forward_mode))return;
  if(!low_)unsupported("DeepSeek low-ratio sources without low-ratio configuration");
  auto metadata=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!metadata)throw std::logic_error("DeepSeek low-ratio source metadata is missing");
  auto& m=*metadata;auto& s=*low_;const auto ratio=s.ratios_.at(layer);
  if(positions.numel()!=m.positions.numel())throw std::invalid_argument("DeepSeek source positions differ from metadata");
  if(run_compressor && s.sources_.at(layer) && !(m.late_tail && layer==s.last_source_))
    s.sources_[layer]->forward(x,m.requests,m.positions,m.raw_locations,m.compressed_locations[ratio],m.decode,
        m.compress_draft_len,m.compress_extend_start,m.compress_extend_lengths);
  if(run_indexer && s.indexers_.at(layer))index(layer,x,q_lora,m);
}
std::int64_t DeepseekV4AttnBackend::late_layer_start() const {
  return low_ && low_->bounded_replay_ ? low_->last_source_ : -1;
}
std::int64_t DeepseekV4AttnBackend::prefix_cache_replay_tail_tokens() const {
  return late_layer_start() >= 0 ? low_->window_ : 0;
}
std::optional<std::int64_t> DeepseekV4AttnBackend::late_layer_num_tokens(const ForwardBatch& batch) const {
  // An extend's tail rows (deepseek_v41_late_layer_tail_rows), and every row
  // otherwise.
  if(late_layer_start()<0)return std::nullopt;
  if(batch.forward_mode!=ForwardMode::EXTEND)return batch.input_ids.size(0);
  if(!batch.extend_seq_lens_cpu || batch.extend_seq_lens_cpu->empty())
    unsupported("DeepSeek late-layer rows without host extend lengths");
  const std::vector<std::int64_t> extend(batch.extend_seq_lens_cpu->begin(),
                                         batch.extend_seq_lens_cpu->end());
  std::optional<std::vector<std::int64_t>> logprob_starts;
  if(batch.return_logprob) {
    if(!batch.extend_logprob_start_lens_cpu || batch.extend_logprob_start_lens_cpu->size()!=extend.size())
      unsupported("DeepSeek late-layer rows without logprob start lengths");
    logprob_starts=std::vector<std::int64_t>(batch.extend_logprob_start_lens_cpu->begin(),
                                             batch.extend_logprob_start_lens_cpu->end());
  }
  return deepseek_v41_late_layer_tail_rows(extend,low_->window_,
      deepseek_v41_late_layer_whole_extend(extend,
          batch.capture_hidden_mode==CaptureHiddenMode::FULL,low_->dspark_,logprob_starts));
}
std::int64_t DeepseekV4AttnBackend::late_layer_tail_rows(const ForwardBatch& batch) const {
  if(late_layer_start()<0)unsupported("DeepSeek late-layer rows without bounded replay");
  if(batch.forward_mode!=ForwardMode::EXTEND)return batch.input_ids.size(0);
  auto m=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!m || m->decode)unsupported("DeepSeek late-layer rows without extend metadata");
  if(m->late_tail)return m->positions.numel();
  return deepseek_v41_late_layer_layout(m->sequence_lengths,
      m->extend_lengths,low_->window_,m->whole_extend).rows.size();
}
std::shared_ptr<AttentionMetadata> DeepseekV4AttnBackend::enter_late_layer_tail(ForwardBatch&) {
  auto full=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!low_ || !full)unsupported("DeepSeek late-layer tail without low-ratio metadata");
  auto [rows,tail]=prepare_tail(*full,full->request_slots,full->full_to_swa,full->whole_extend);
  tail.tail_rows=std::move(rows);
  forward_metadata=std::make_shared<DSV4LowRatioMetadata>(std::move(tail));
  return full;
}
void DeepseekV4AttnBackend::exit_late_layer_tail(
    const std::shared_ptr<AttentionMetadata>& saved,ForwardBatch&) {
  auto full=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(saved);
  auto tail=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(forward_metadata);
  if(!full || full->late_tail || !tail || !tail->late_tail)
    unsupported("DeepSeek late-layer tail restore without saved metadata");
  forward_metadata=std::move(full);
}
}  // namespace qvac_grid
