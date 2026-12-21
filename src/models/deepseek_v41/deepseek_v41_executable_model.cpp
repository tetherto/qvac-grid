#include "qvac_grid/models/deepseek_v41/deepseek_v41_executable_model.h"
#include "qvac_grid/model_executor/debug_tensor_dump.h"
#include <algorithm>
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_multimodal.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer_dp.h"
namespace qvac_grid {
void deepseek_v41_select_auxiliary_rows(std::vector<at::Tensor>& features,
    const at::Tensor& rows) {
  if(rows.dim()!=1 || rows.scalar_type()!=at::kLong)
    throw std::invalid_argument("invalid auxiliary row indices");
  for(auto& feature:features)if(feature.defined()) {
    if(feature.dim()!=2 || feature.device()!=rows.device())
      throw std::invalid_argument("invalid auxiliary feature rows");
    feature=feature.index_select(0,rows);
  }
}
DeepseekV41ExecutableModel::Layers DeepseekV41ExecutableModel::make_layers(
    DeepseekV41Parameters& p,const json::Value& raw,const PackageKernels& kernels,
    DeepseekAotOps& ops,LinearParallelGroup tp) {
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  Layers layers;
  for(std::int64_t l=0,n=c.at("num_hidden_layers").integer();l<n;++l)
    layers.push_back(std::make_unique<DeepseekV41DecoderLayer>(p,c,kernels,ops,
        kernels.deep_gemm().num_sms(),l,tp,true));
  return layers;
}
DeepseekV41ExecutableModel::DeepseekV41ExecutableModel(Loader load,
    const json::Value& raw,const PackageKernels& kernels,DeepseekAotOps& ops,LinearParallelGroup tp,
    AllReduce reduce,AllGather gather):load_(std::move(load)),raw_(raw),tp_(tp),kernels_(&kernels),ops_(&ops),
    all_reduce_(std::move(reduce)),all_gather_(std::move(gather)) {
  dump_rank_=tp.rank_in_group==0;
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw));
  vocab_=c.at("vocab_size").integer();hc_=c.at("hc_mult").integer();eps_=c.at("rms_norm_eps").number();
  hidden_=c.at("hidden_size").integer();
  logits_.emplace(LogitsProcessorConfig{.vocab_size=vocab_},&kernels);
  if(!load_ || !all_reduce_ || !all_gather_)throw std::invalid_argument("V4.1 target requires a loader and TP transport");
  const auto n=c.at("num_hidden_layers").integer();hash_layers_.assign(n,-1);
  const auto& engram=c.at("engram_layer_ids").array();
  for(std::size_t i=0;i<engram.size();++i)hash_layers_.at(engram[i].integer())=i;
}
void DeepseekV41ExecutableModel::load_weights() {
  if(embedding_)throw std::logic_error("V4.1 target weights are already loaded");
  auto& p=load_();
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw_));
  embedding_=&p.linear("model.embed_tokens");
  head_=dynamic_cast<ParallelLMHead*>(&p.linear("lm_head"));
  norm_=p.tensor("model.norm.weight");
  vision_=p.vision();
  expert_layout_prefill_=p.expert_layout_prefill_policy();
  if(vision_)image_token_id_=c.at("image_token_id").integer();
  if(!head_)throw std::invalid_argument("V4.1 target requires LM head and TP transport");
  layers_=make_layers(p,c,*kernels_,*ops_,tp_);
  // Not after the last layer, nor before an Engram layer.
  for(std::size_t l=0;l+1<layers_.size();++l)
    if(!layers_[l+1]->has_engram())layers_[l]->bind_next_attention(layers_[l+1]->attention_hc());
  if(!layers_.empty() && layers_.front()->supports_stats_stream()) {
    hc_stats_stream_=c10::cuda::getStreamFromPool(false,norm_.get_device());
    for(auto& layer:layers_)layer->bind_stats_stream(*hc_stats_stream_);
  }
}
void DeepseekV41ExecutableModel::bind_cache(DeepseekV4AttnBackend& attention,DeepseekV41KvPool& pool,
    std::unique_ptr<DeepseekV41EngramHistory> history,at::Tensor table,at::Tensor mapping) {
  if(!embedding_ || pool_)throw std::logic_error("V4.1 binds its pools once, after loading");
  const auto c=deepseek_v41_config_defaults(normalize_deepseek_v41_config(raw_));
  if(!c.at("engram_layer_ids").array().empty() && !history)
    throw std::invalid_argument("V4.1 target requires tokenizer-derived Engram history metadata");
  attention_=&attention;pool_=&pool;history_=std::move(history);
  table_=std::move(table);mapping_=std::move(mapping);
}
void DeepseekV41ExecutableModel::alloc_memory_pool() {
  if(!pool_)throw std::logic_error("V4.1 alloc_memory_pool requires its profiled pools");
}
void DeepseekV41ExecutableModel::restore_history(std::int64_t slot,const std::vector<std::int64_t>& prefix) {
  if(!history_)return;
  if(!vision_){history_->restore(slot,prefix);return;}
  const auto count=std::min<std::size_t>(prefix.size(),history_->history().size(1));
  std::vector<std::int64_t> tail(prefix.end()-count,prefix.end());
  history_->restore(slot,deepseek_v41_language_ids(tail,image_token_id_));
}
void DeepseekV41ExecutableModel::prepare_multimodal_inputs(ForwardBatch& batch) {
  // Image prefill excludes decode and target verify: speculative rounds use
  // vocabulary IDs and the target-prefilled KV/features.
  if(bypass_deepseek_v41_image_prefill(batch.forward_mode))return;
  if(!vision_)throw std::invalid_argument("V4.1 image inputs require the checkpoint vision tower");
  mm_embedding_.prepare(batch,{vocab_,[&](const at::Tensor& ids) {
    // Under attention DP the embedding is replicated (enable_tp=False).
    auto value=embedding_->forward(ids);if(!dp_)all_reduce_(value);return value;
  },[&](std::span<const MultimodalDataItem* const> items) {
    std::vector<at::Tensor> out;
    for(const auto* item:items) {
      const auto [h,w]=deepseek_v41_vision_grid(*item);
      auto patches=multimodal_tensor(item->feature,batch.device,at::kBFloat16);
      out.push_back(vision_->image_span(patches,h,w));
    }
    return out;
  }});
}
void DeepseekV41ExecutableModel::end_sequence(std::int64_t slot) {
  if(history_)history_->release(slot);
}
void DeepseekV41ExecutableModel::configure_dspark(std::vector<std::int64_t> ids) {
  if(!dspark_layers_.empty() || ids.empty())throw std::invalid_argument("DSpark target feature capture already configured or empty");
  for(auto id:ids)if(id<0 || id>=static_cast<std::int64_t>(layers_.size()))throw std::invalid_argument("DSpark target capture layer out of range");
  dspark_layers_=std::move(ids);
}
void DeepseekV41ExecutableModel::set_dp_attention(DeepseekV4DpAttention dp,bool enable_dp_lm_head) {
  if(dp_ || !embedding_ || !dp.tp || !dp.attn_tp || !dp.kernels || dp.config.topology.attn_dp_size()<=1)
    throw std::invalid_argument("V4.1 attention DP requires loaded weights, its groups, kernels and DP > 1");
  logits_.emplace(LogitsProcessorConfig{.vocab_size=vocab_,.enable_dp_attention=true,
      .enable_dp_lm_head=enable_dp_lm_head},kernels_,2048,
      DpAttentionLogitsContext{dp.config,dp.tp,dp.attn_tp});
  dp_=std::move(dp);
}
LogitsProcessorOutput DeepseekV41ExecutableModel::compute_logits(const at::Tensor& hidden,
    const LogitsMetadata& lm) {
  return logits_->forward(hidden,lm,{[&](const at::Tensor& x){return head_->logits(x);}},
      [&](const std::vector<at::Tensor>& shards){return all_gather_(shards.at(0));});
}
ModelRunnerOutput DeepseekV41ExecutableModel::forward_idle(ForwardBatch& b) {
  const auto call=make_deepseek_v4_dp_layer_call(b,*dp_,all_reduce_);
  // A shard without rows still shares its late-layer rows and enters the late
  // layers' DP layout.
  const auto late_start=attention_->late_layer_start();
  std::optional<std::vector<std::int64_t>> late_counts;
  if(late_start>=0 && b.is_extend_in_batch)
    late_counts=deepseek_v41_late_layer_dp_counts(b,b.input_ids.size(0),*dp_);
  std::optional<DeepseekV41LateLayerDpSaved> saved_dp;
  std::optional<DeepseekV4LayerCall> late_call;
  for(std::size_t l=0;l<layers_.size();++l) {
    if(late_counts && static_cast<std::int64_t>(l)==late_start) {
      saved_dp=deepseek_v41_enter_late_layer_dp(b,*late_counts,*dp_);
      late_call=make_deepseek_v4_late_dp_layer_call(b,*dp_,all_reduce_,b.input_ids.size(0),
          vision_?b.input_ids:at::Tensor{});
    }
    layers_[l]->forward_idle(late_call?*late_call:call);
  }
  if(saved_dp)deepseek_v41_exit_late_layer_dp(b,std::move(*saved_dp));
  ModelRunnerOutput out;out.state_updated=true;
  out.logits_output=compute_logits(at::empty({0,hidden_},norm_.options().dtype(at::kBFloat16)),
      LogitsMetadata::from_forward_batch(b));
  return out;
}
void DeepseekV41ExecutableModel::commit_verified(DeepseekV41VerifyInput& input,const at::Tensor& commits) {
  if(!input.metadata)throw std::invalid_argument("DSpark verify metadata missing at commit");
  if(history_)history_->commit_verified(input.history,commits);
}
void DeepseekV41ExecutableModel::prepare_verify(ForwardBatch& b) {
  auto input=std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info);
  if(dspark_layers_.empty() || !input || !b.extend_seq_lens_cpu)
    throw std::invalid_argument("V4.1 target verify requires DSpark and typed metadata");
  input->metadata=std::make_shared<DSV4LowRatioMetadata>(attention_->prepare(b.positions,
      b.req_pool_indices,b.out_cache_loc,table_,mapping_,b.seq_lens_cpu,
      std::vector<std::int64_t>(b.extend_seq_lens_cpu->begin(),b.extend_seq_lens_cpu->end()),false,true));
}
ModelRunnerOutput DeepseekV41ExecutableModel::forward(ForwardBatch& b,std::int64_t split) {
  if(split!=1)throw std::invalid_argument("V4.1 pipeline parallelism is not supported");
  const auto mode=b.forward_mode;
  if(mode==ForwardMode::TARGET_VERIFY) {
    auto input=std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info);
    if(dspark_layers_.empty() || !input || !input->metadata)
      throw std::invalid_argument("V4.1 target verify requires DSpark and typed verify metadata");
    return forward_prepared(b,input->metadata);
  }
  // ModelRunner selected a captured breakable prefill bucket.
  if(b.prefill_cuda_graph_num_tokens>0)return forward_prefill_graph(b);
  // Attention DP: the MLP-synchronized batch is padded for the row
  // transports; attention, Engram hashing and mHC run on this shard's real
  // rows, and a shard without rows still enters every DP collective.
  const bool dp=dp_ && b.global_num_tokens_cpu;
  if(dp && (!b.original_num_tokens || !b.original_batch_size))
    throw std::logic_error("V4.1 attention DP requires an MLP-synchronized batch");
  // One eager prefill forward, on a shard with rows or without.
  if(dp && b.is_extend_in_batch && expert_layout_prefill_) {
    std::int64_t gathered=0;
    for(const auto count:*b.global_num_tokens_cpu)gathered+=count;
    expert_layout_prefill_->add_prefill(gathered);
  }
  if(dp && *b.original_num_tokens==0)return forward_idle(b);
  if(mode!=ForwardMode::EXTEND && mode!=ForwardMode::DECODE && mode!=ForwardMode::IDLE)
    throw std::invalid_argument("V4.1 target supports EXTEND/DECODE/IDLE; speculation and mixed chunks are not implemented");
  if(mode==ForwardMode::IDLE) {
    ModelRunnerOutput out;out.logits_output.next_token_logits=at::empty({0,vocab_},norm_.options().dtype(at::kFloat));return out;
  }
  const auto requests=dp ? *b.original_batch_size : static_cast<std::int64_t>(b.seq_lens_cpu.size());
  const auto tokens=dp ? *b.original_num_tokens : b.positions.size(0);
  std::vector<std::int64_t> extend;
  if(mode==ForwardMode::DECODE)extend.assign(requests,1);
  else {
    if(!b.extend_seq_lens_cpu || static_cast<std::int64_t>(b.extend_seq_lens_cpu->size())<requests)
      throw std::invalid_argument("V4.1 extend requires scheduler-owned CPU lengths");
    extend.assign(b.extend_seq_lens_cpu->begin(),b.extend_seq_lens_cpu->begin()+requests);
  }
  const std::vector<std::int64_t> lengths(b.seq_lens_cpu.begin(),b.seq_lens_cpu.begin()+requests);
  auto metadata=attention_->prepare(b.positions.narrow(0,0,tokens),b.req_pool_indices.narrow(0,0,requests),
      b.out_cache_loc.narrow(0,0,tokens),table_,mapping_,lengths,extend,mode==ForwardMode::DECODE);
  return forward_prepared(b,std::make_shared<DSV4LowRatioMetadata>(std::move(metadata)));
}
DSV4LowRatioMetadata DeepseekV41ExecutableModel::prepare_decode_graph_metadata(ForwardBatch& b) {
  if(b.forward_mode!=ForwardMode::DECODE)
    throw std::invalid_argument("V4.1 decode graph metadata requires DECODE");
  auto metadata=attention_->prepare(b.positions,b.req_pool_indices,b.out_cache_loc,
      table_,mapping_,b.seq_lens_cpu,std::vector<std::int64_t>(b.batch_size,1),true);
  // Full-capacity score buffers for the captured paged indexer. Actual device
  // lengths mask unused keys and are refreshed for every replay.
  metadata.max_sequence_length=table_.size(1);
  return metadata;
}
ModelRunnerOutput DeepseekV41ExecutableModel::forward_prepared(ForwardBatch& b,
    std::shared_ptr<DSV4LowRatioMetadata> prepared) {
  if(!prepared)throw std::invalid_argument("DeepSeek attention metadata is missing");
  ForwardContextScope context({*attention_});
  auto input=std::make_shared<DSV4LowRatioInput>();input->metadata=prepared;
  {
    struct RestoreInput {
      ForwardBatch& batch;std::shared_ptr<AttentionSpecInput> saved;
      ~RestoreInput() {batch.spec_info=std::move(saved);}
    } restore{b,b.spec_info};
    b.spec_info=input;attention_->init_forward_metadata(b);
  }
  std::shared_ptr<AttentionMetadata> saved_tail;
  const auto mode=b.forward_mode;
  const auto extend=prepared->extend_lengths;
  // Attention DP: this forward's layer transports; an eager MLP-synchronized
  // batch is narrowed to its real rows (a DP decode graph's static batch has
  // no padding of its own: every bucket row is a row).
  const bool dp=dp_ && b.global_num_tokens_cpu;
  const DeepseekV4LayerCall call=dp ? make_deepseek_v4_dp_layer_call(b,*dp_,all_reduce_,
      vision_?deepseek_v41_model_input_ids(b.input_ids,image_token_id_,mode):at::Tensor{})
                                    : DeepseekV4LayerCall(all_reduce_);
  std::int64_t tokens=b.input_ids.size(0),requests=b.req_pool_indices.size(0);
  if(dp && b.original_num_tokens) {
    if(!b.original_batch_size)throw std::logic_error("V4.1 DP batch lacks its real request count");
    tokens=*b.original_num_tokens;requests=*b.original_batch_size;
  }
  const auto rows=[](const at::Tensor& t,std::int64_t n){return t.defined() && t.size(0)>n ? t.narrow(0,0,n) : t;};
  const auto batch_ids=rows(b.input_ids,tokens),batch_positions=rows(b.positions,tokens);
  const auto batch_locations=rows(b.out_cache_loc,tokens),batch_slots=rows(b.req_pool_indices,requests);
  const auto batch_extend=rows(b.extend_seq_lens,requests);
  auto model_ids=vision_?deepseek_v41_model_input_ids(batch_ids,image_token_id_,mode):batch_ids;
  const auto history_rows=rows(b.engram_history,requests);
  auto predecessors=vision_?deepseek_v41_language_ids(history_rows,image_token_id_):history_rows;
  if(predecessors.defined())predecessors=predecessors.to(at::kInt);
  at::Tensor hashes;
  if(history_) {
    if(mode==ForwardMode::DECODE)hashes=history_->decode(model_ids,batch_positions,batch_slots,batch_locations);
    else if(mode==ForwardMode::TARGET_VERIFY) {
      auto input=std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info);
      auto lens=batch_extend.to(at::kInt),starts=(lens.cumsum(0,at::kInt)-lens).contiguous();
      input->history=history_->verify(model_ids,batch_positions,batch_slots,starts,batch_locations);
      hashes=input->history.hashes;
    } else {
      auto lens=batch_extend.to(at::kInt),starts=(lens.cumsum(0,at::kInt)-lens).contiguous();
      hashes=history_->extend(model_ids,batch_positions,batch_slots,starts,lens,batch_locations,model_ids.numel(),predecessors);
    }
  }
  if(dump_rank_ && debug_tensor_dump_enabled()) debug_tensor_dump("input_ids",batch_ids);
  auto hidden=rows(b.input_embeds,tokens);
  // Under attention DP the embedding is replicated (enable_tp=False).
  if(!hidden.defined()){hidden=embedding_->forward(model_ids);if(!dp_)all_reduce_(hidden);}
  DeepseekHcState state{ops_->hc_broadcast(hidden,hc_),{}};
  auto input_ids=model_ids;
  auto lm=LogitsMetadata::from_forward_batch(b);
  std::vector<at::Tensor> auxiliary(dspark_layers_.size());
  at::Tensor auxiliary_rows;
  if(vision_)for(auto& row:lm.input_logprob_rows)
    row.token_ids=deepseek_v41_language_ids(row.token_ids,image_token_id_);
  hidden=at::Tensor{};
  const auto late_start=attention_->late_layer_start();
  if(mode==ForwardMode::EXTEND && late_start>=0) {
    // The late-layer readers that keep their whole extend, known before the
    // forward.
    std::optional<std::vector<std::int64_t>> logprob_starts;
    if(b.return_logprob) {
      if(!b.extend_logprob_start_lens_cpu || b.extend_logprob_start_lens_cpu->size()!=extend.size())
        throw std::invalid_argument("V4.1 late-layer logprob metadata missing");
      logprob_starts=std::vector<std::int64_t>(b.extend_logprob_start_lens_cpu->begin(),
          b.extend_logprob_start_lens_cpu->end());
    }
    prepared->whole_extend=deepseek_v41_late_layer_whole_extend(extend,
        b.capture_hidden_mode==CaptureHiddenMode::FULL,!dspark_layers_.empty(),logprob_starts);
  }
  // With an extend in the DP batch, the late layers' MoE gather spans every
  // rank's tail rows.
  std::optional<std::vector<std::int64_t>> late_dp_counts;
  if(dp && late_start>=0 && b.is_extend_in_batch)
    late_dp_counts=deepseek_v41_late_layer_dp_counts(b,attention_->late_layer_tail_rows(b),*dp_);
  std::optional<DeepseekV41LateLayerDpSaved> saved_dp;
  std::optional<DeepseekV4LayerCall> late_call;
  // A full-row layer may return before its second two-batch child's rows
  // are back; the next full-row layer finishes them (DeepseekV41DecoderLayer).
  DeepseekV41DecoderLayer::PendingRows pending;
  const auto finish_pending=[&]() { if(pending){auto finish=std::move(pending);pending={};finish();} };
  for(std::size_t l=0;l<layers_.size();++l) {
    if(mode==ForwardMode::EXTEND && static_cast<std::int64_t>(l)==late_start) {
      finish_pending();
      attention_->write_tail_source(layers_[l]->tail_source_input(state),*prepared);
      saved_tail=attention_->enter_late_layer_tail(b);
      prepared=std::dynamic_pointer_cast<DSV4LowRatioMetadata>(attention_->forward_metadata);
      const auto& rows=prepared->tail_rows;
      // A new state: the MoE post's cached attention input has the old rows.
      state={state.residual.index_select(0,rows),
             state.pre.defined() ? state.pre.index_select(0,rows) : at::Tensor{}};
      input_ids=input_ids.index_select(0,rows);
      if(hashes.defined())hashes=hashes.index_select(0,rows);
      lm.extend_seq_lens=host_tensor(prepared->extend_lengths,at::kLong,b.positions.device());
      for(std::size_t r=0;r<lm.input_logprob_rows.size();++r) {
        auto& row=lm.input_logprob_rows[r];
        row.extend_logprob_start-=row.extend_len-prepared->extend_lengths[r];
        row.extend_len=prepared->extend_lengths[r];
      }
      if(!dspark_layers_.empty()) {
        deepseek_v41_select_auxiliary_rows(auxiliary,rows);
        auxiliary_rows=rows;
      }
    }
    if(late_dp_counts && static_cast<std::int64_t>(l)==late_start) {
      saved_dp=deepseek_v41_enter_late_layer_dp(b,*late_dp_counts,*dp_);
      // This shard's late rows: its tail (extend) or every row; attention
      // TP 1 leaves no MLP-sync padding to add.
      const auto late_rows=(*late_dp_counts)[late_dp_counts->size()>1
          ? dp_->config.topology.attn_dp_rank(dp_->config.tp_rank) : 0];
      at::Tensor late_ids;
      if(vision_)late_ids=input_ids.size(0)==late_rows ? input_ids
          : at::constant_pad_nd(input_ids,{0,late_rows-input_ids.size(0)});
      late_call=make_deepseek_v4_late_dp_layer_call(b,*dp_,all_reduce_,late_rows,late_ids);
    }
    auto layer_hash=hash_layers_[l]<0?at::Tensor{}:hashes.select(1,hash_layers_[l]);
    std::function<void(const at::Tensor&)> capture;
    const auto feature=std::find(dspark_layers_.begin(),dspark_layers_.end(),static_cast<std::int64_t>(l));
    if(feature!=dspark_layers_.end())capture=[&,index=feature-dspark_layers_.begin()](const at::Tensor& residual) {
      auto& out=auxiliary[index];out=at::empty({residual.size(0),residual.size(2)},residual.options());
      ops_->mhc_stream_mean(residual,out);
    };
    // A full-row extend may split the attention around a two-batch MoE.
    const DeepseekV41DecoderLayer::AttentionStages stages{
        [&](const at::Tensor& x){return attention_->forward_low_ratio_layer_core(l,x,b);},
        [&](const at::Tensor& core,std::int64_t start,std::int64_t rows){
          return attention_->project_low_ratio_output(l,core,start,rows);},
        [&](const at::Tensor& x,std::int64_t start,std::int64_t rows){
          return attention_->prepare_low_ratio_rows(l,x,start,rows);},
        [&](const at::Tensor& x,const at::Tensor& q_lora){
          return attention_->forward_low_ratio_layer_prepared(l,x,q_lora,b);}};
    const bool full_rows=mode==ForwardMode::EXTEND && !late_call;
    // The next layer must be a full-row layer to finish this one's rows.
    const auto next=static_cast<std::int64_t>(l)+1;
    const bool defer=full_rows && next<static_cast<std::int64_t>(layers_.size()) && (late_start<0 || next<late_start);
    DeepseekV41DecoderLayer::PendingRows outgoing;
    state=layers_[l]->forward(std::move(state),input_ids,layer_hash,
        [&](const at::Tensor& x){return attention_->forward_low_ratio_layer(l,x,b);},
        late_call?*late_call:call,capture,mode,
        full_rows ? &stages : nullptr,&pending,defer ? &outgoing : nullptr);
    finish_pending();
    pending=std::move(outgoing);
  }
  finish_pending();
  if(saved_dp)deepseek_v41_exit_late_layer_dp(b,std::move(*saved_dp));
  if(saved_tail)attention_->exit_late_layer_tail(saved_tail,b);
  hidden=deepseek_hc_final_norm(*kernels_,*ops_,state,norm_,eps_);
  ModelRunnerOutput out;out.state_updated=true;
  out.logits_output=compute_logits(hidden,lm);
  if(!auxiliary.empty()){out.logits_output.hidden_states=at::cat(auxiliary,1);out.logits_output.hidden_states_token_indices=auxiliary_rows;}
  if(dump_rank_ && debug_tensor_dump_enabled()) {
    debug_tensor_dump("model.norm",hidden);
    debug_tensor_dump("logits",out.logits_output.next_token_logits);
  }
  return out;
}
}  // namespace qvac_grid
