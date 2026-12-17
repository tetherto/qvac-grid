#include "qvac_grid/models/deepseek_v41/deepseek_v41_executable_model.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_multimodal.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include <algorithm>
#include <iostream>

namespace qvac_grid {
// Prefill graph capture under the breakable backend: the shared runner calls
// back per bucket.
class DeepseekV41ExecutableModel::PrefillCapture final : public PrefillCudaGraphModel {
 public:
  explicit PrefillCapture(DeepseekV41ExecutableModel& model):model_(model) {}
  void capture_prefill_shape(std::int64_t padded,std::int64_t live) override {
    model_.capture_prefill_shape(padded,live);
  }
  // The tail graphs are captured here, after every prefill bucket, while the
  // startup capture holds the ranks.
  void finish_prefill_capture() override { model_.capture_tail_graphs(); }
 private:
  DeepseekV41ExecutableModel& model_;
};

namespace {
// Prefill-graph shapes of at least this many tokens run the decoder replay tail
// in a break.
constexpr std::int64_t kTailBreakTokens=2048;
// The largest tail-graph row bucket; buckets step by the SWA window.
constexpr std::int64_t kTailGraphMaxRows=2048;
// Bucket rows: live rows first, padding rows zero (token 0 at position 0,
// late-tail gathers of row 0).
at::Tensor pad_rows(const at::Tensor& t,std::int64_t rows) {
  if(t.size(0)>rows)throw std::invalid_argument("V4.1 prefill graph rows exceed the bucket");
  if(t.size(0)==rows)return t.contiguous();
  auto shape=t.sizes().vec();shape[0]=rows;
  auto out=at::zeros(shape,t.options());
  out.narrow(0,0,t.size(0)).copy_(t);
  return out;
}
std::vector<std::int64_t> with_rows(std::int64_t rows,const std::vector<std::int64_t>& trailing) {
  std::vector<std::int64_t> shape{rows};
  shape.insert(shape.end(),trailing.begin(),trailing.end());
  return shape;
}
std::vector<std::int64_t> trailing(const at::Tensor& t) {
  return std::vector<std::int64_t>(t.sizes().begin()+1,t.sizes().end());
}
}  // namespace

void DeepseekV41ExecutableModel::release_cuda_graphs() {
  // The runner owns the breakable segments (ModelRunner::release_cuda_graphs).
  prefill_graph_runner_=nullptr;
  tail_graphs_=nullptr;tail_graph_max_rows_=0;
  if(attention_)attention_->release_prefill_graph();
}

CudaGraphInit::Prefill DeepseekV41ExecutableModel::prefill_graph_init(ModelRunner& runner,
    const std::vector<std::int64_t>& buckets,std::int64_t max_capture_tokens) {
  if(prefill_runner_ || buckets.empty() || !attention_ || !pool_ || dp_)
    throw std::invalid_argument("V4.1 breakable prefill graphs require buckets, bound pools and no attention DP");
  prefill_runner_=&runner;
  prefill_capture_=std::make_shared<PrefillCapture>(*this);
  CudaGraphInit::Prefill init;
  init.token_buckets=buckets;
  init.max_capture_tokens=max_capture_tokens;
  // Image rows replace token embeddings; those forwards stay eager.
  init.supports_input_embeds=false;
  init.breakable=true;
  init.capture_barrier=[&runner] { if(auto group=runner.group()) group->barrier(); };
  init.model=prefill_capture_.get();
  init.on_built=[this](PrefillCudaGraphRunner& graphs) { prefill_graph_runner_=&graphs; };
  if(attention_->late_layer_start()>=0 && buckets.back()>=kTailBreakTokens) {
    // One graph per device (process-local ranks may share one), as the
    // runner's own graphs.
    auto devices=runner.devices();
    std::sort(devices.begin(),devices.end());
    devices.erase(std::unique(devices.begin(),devices.end()),devices.end());
    tail_graphs_=std::make_unique<BreakableCudaGraph>(devices,init.capture_barrier);
    tail_graph_step_=attention_->prefix_cache_replay_tail_tokens();
    if(tail_graph_step_<=0)throw std::logic_error("V4.1 tail graphs require the SWA window");
  }
  return init;
}

void DeepseekV41ExecutableModel::capture_prefill_shape(std::int64_t padded,std::int64_t live) {
  // One dummy request on the reserved padding row 0 and KV location 0, as
  // the decode buckets capture. Live requests never own row 0, so its
  // pending pairs stay scratch.
  ScheduleBatch schedule;
  schedule.forward_mode=ForwardMode::EXTEND;
  schedule.input_ids.assign(live,1);
  schedule.req_pool_indices={0};
  schedule.seq_lens={live};
  schedule.out_cache_loc.assign(live,0);
  schedule.extend_seq_lens=std::vector<std::int32_t>{static_cast<std::int32_t>(live)};
  schedule.extend_prefix_lens=std::vector<std::int32_t>{0};
  auto batch=ForwardBatch::init_new(schedule,prefill_runner_->device());
  batch.prefill_cuda_graph_num_tokens=padded;
  (void)forward_prefill_graph(batch);
  if(history_)history_->release(0);
}

ModelRunnerOutput DeepseekV41ExecutableModel::forward_prefill_graph(ForwardBatch& b) {
  if(!prefill_graph_runner_ || b.prefill_cuda_graph_num_tokens<=0 ||
     b.forward_mode!=ForwardMode::EXTEND || dp_ || b.input_embeds.defined())
    throw std::logic_error("V4.1 prefill graph requires an ordinary extend within a captured bucket");
  const auto requests=static_cast<std::int64_t>(b.seq_lens_cpu.size());
  if(!b.extend_seq_lens_cpu || static_cast<std::int64_t>(b.extend_seq_lens_cpu->size())<requests)
    throw std::invalid_argument("V4.1 extend requires scheduler-owned CPU lengths");
  const std::vector<std::int64_t> extend(b.extend_seq_lens_cpu->begin(),b.extend_seq_lens_cpu->begin()+requests);
  const std::vector<std::int64_t> lengths(b.seq_lens_cpu.begin(),b.seq_lens_cpu.end());
  auto full=std::make_shared<DSV4LowRatioMetadata>(attention_->prepare(b.positions,b.req_pool_indices,
      b.out_cache_loc,table_,mapping_,lengths,extend,false));
  return run_prefill_graph(b,std::move(full));
}

ModelRunnerOutput DeepseekV41ExecutableModel::run_prefill_graph(ForwardBatch& b,
    std::shared_ptr<DSV4LowRatioMetadata> full) {
  const auto padded=b.prefill_cuda_graph_num_tokens;
  const auto tokens=b.positions.size(0);
  const auto requests=b.req_pool_indices.size(0);
  ForwardContextScope context({*attention_});
  {
    struct RestoreInput {
      ForwardBatch& batch;std::shared_ptr<AttentionSpecInput> saved;
      ~RestoreInput() {batch.spec_info=std::move(saved);}
    } restore{b,b.spec_info};
    auto input=std::make_shared<DSV4LowRatioInput>();input->metadata=full;
    b.spec_info=input;attention_->init_forward_metadata(b);
  }
  auto model_ids=vision_?deepseek_v41_model_input_ids(b.input_ids,image_token_id_,ForwardMode::EXTEND):b.input_ids;
  // The Engram hasher reads per-request history rows, so hashing (and the
  // history transition) runs before the replay.
  at::Tensor hashes;
  if(history_) {
    auto predecessors=b.engram_history.defined() ? b.engram_history.narrow(0,0,requests) : at::Tensor{};
    if(vision_ && predecessors.defined())predecessors=deepseek_v41_language_ids(predecessors,image_token_id_);
    if(predecessors.defined())predecessors=predecessors.to(at::kInt);
    auto lens=b.extend_seq_lens.narrow(0,0,requests).to(at::kInt),starts=(lens.cumsum(0,at::kInt)-lens).contiguous();
    hashes=history_->extend(model_ids,b.positions,b.req_pool_indices,starts,lens,b.out_cache_loc,
        model_ids.numel(),predecessors);
  }
  auto lm=LogitsMetadata::from_forward_batch(b);
  if(vision_)for(auto& row:lm.input_logprob_rows)
    row.token_ids=deepseek_v41_language_ids(row.token_ids,image_token_id_);
  // Entering the late-layer tail: the tail metadata depends only on this
  // forward's full metadata, so it is planned before the replay and the breaks
  // swap it in; the captured late layers gather the bucket's tail rows.
  const auto late_start=attention_->late_layer_start();
  std::shared_ptr<DSV4LowRatioMetadata> tail;
  if(late_start>=0) {
    std::optional<std::vector<std::int64_t>> logprob_starts;
    if(b.return_logprob) {
      if(!b.extend_logprob_start_lens_cpu || b.extend_logprob_start_lens_cpu->size()!=full->extend_lengths.size())
        throw std::invalid_argument("V4.1 late-layer logprob metadata missing");
      logprob_starts=std::vector<std::int64_t>(b.extend_logprob_start_lens_cpu->begin(),
          b.extend_logprob_start_lens_cpu->end());
    }
    full->whole_extend=deepseek_v41_late_layer_whole_extend(full->extend_lengths,
        b.capture_hidden_mode==CaptureHiddenMode::FULL,!dspark_layers_.empty(),logprob_starts);
    auto [rows,planned]=attention_->prepare_tail(*full,full->request_slots,full->full_to_swa,full->whole_extend);
    planned.tail_rows=std::move(rows);
    tail=std::make_shared<DSV4LowRatioMetadata>(std::move(planned));
    lm.extend_seq_lens=host_tensor(tail->extend_lengths,at::kLong,b.positions.device());
    for(std::size_t r=0;r<lm.input_logprob_rows.size();++r) {
      auto& row=lm.input_logprob_rows[r];
      row.extend_logprob_start-=row.extend_len-tail->extend_lengths[r];
      row.extend_len=tail->extend_lengths[r];
    }
  }
  std::vector<at::Tensor> inputs{pad_rows(model_ids,padded),pad_rows(b.positions,padded)};
  if(history_)inputs.push_back(pad_rows(hashes,padded));
  if(tail) {
    inputs.push_back(pad_rows(tail->tail_rows,padded));
    inputs.push_back(pad_rows(tail->positions,padded));
  }
  attention_->bind_prefill_graph({full,tail,&b});
  prefill_tail_live_=tail;prefill_batch_live_=&b;
  std::vector<at::Tensor> result;
  try {
    result=prefill_graph_runner_->run_breakable(inputs,
        [this](const BreakableCudaGraph::Tensors& in) { return prefill_graph_body(in); },
        [this](const std::function<void()>& capture) {
          auto collectives=prefill_runner_->graph_capture();capture();collectives.finish();
        });
  } catch(...) {
    prefill_tail_live_=nullptr;prefill_batch_live_=nullptr;
    attention_->release_prefill_graph();attention_->forward_metadata=full;
    throw;
  }
  prefill_tail_live_=nullptr;prefill_batch_live_=nullptr;
  attention_->release_prefill_graph();
  // As exit_late_layer_tail: later consumers of this forward see its full metadata.
  attention_->forward_metadata=full;
  const auto rows=tail ? tail->positions.numel() : tokens;
  ModelRunnerOutput out;out.state_updated=true;
  out.logits_output=compute_logits(result.at(0).narrow(0,0,rows),lm);
  if(result.size()>1) {
    std::vector<at::Tensor> auxiliary;
    for(std::size_t i=1;i<result.size();++i)auxiliary.push_back(result[i].narrow(0,0,rows));
    out.logits_output.hidden_states=at::cat(auxiliary,1);
    if(tail)out.logits_output.hidden_states_token_indices=tail->tail_rows;
  }
  return out;
}

std::vector<at::Tensor> DeepseekV41ExecutableModel::prefill_graph_body(const std::vector<at::Tensor>& in) {
  std::size_t next=0;
  auto ids=in.at(next++),positions=in.at(next++);
  auto hashes=history_?in.at(next++):at::Tensor{};
  const auto late_start=attention_->late_layer_start();
  at::Tensor gather,tail_positions;
  if(late_start>=0){gather=in.at(next++);tail_positions=in.at(next++);}
  auto hidden=embedding_->forward(ids);all_reduce_(hidden);
  DeepseekHcState state{ops_->hc_broadcast(hidden,hc_),{}};
  hidden=at::Tensor{};
  std::vector<at::Tensor> auxiliary(dspark_layers_.size());
  const DeepseekV4LayerCall call(all_reduce_);
  bool tail=false;
  for(std::size_t l=0;l<layers_.size();++l) {
    if(static_cast<std::int64_t>(l)==late_start) {
      attention_->write_tail_source_prefill_graph(layers_[l]->tail_source_input(state));
      if(ids.size(0)>=kTailBreakTokens) {
        // The tail on its live rows (a bucket's tail can be far smaller than
        // the bucket, e.g. 128 rows of a long prompt's chunk), from a
        // row-bucket graph when one fits.
        const bool pre=state.pre.defined(),hashed=hashes.defined();
        if(!tail_layout_) {
          TailInputLayout layout;
          layout.residual=trailing(state.residual);layout.residual_options=state.residual.options();
          layout.ids_options=ids.options();layout.has_pre=pre;layout.hashed=hashed;
          if(pre){layout.pre=trailing(state.pre);layout.pre_options=state.pre.options();}
          if(hashed){layout.hashes=trailing(hashes);layout.hashes_options=hashes.options();}
          tail_layout_=std::move(layout);
        }
        BreakableCudaGraph::Tensors in{state.residual,ids,gather};
        if(pre)in.push_back(state.pre);
        if(hashed)in.push_back(hashes);
        std::vector<std::size_t> slots;
        for(std::size_t i=0;i<auxiliary.size();++i)
          if(auxiliary[i].defined()){slots.push_back(i);in.push_back(auxiliary[i]);}
        return BreakableCudaGraph::eager(in,[this,l,pre,hashed,slots](const BreakableCudaGraph::Tensors& t) {
          return prefill_tail_break(t,l,pre,hashed,slots);
        });
      }
      // A new state: the MoE post's cached attention input has the old rows.
      state={state.residual.index_select(0,gather),
             state.pre.defined() ? state.pre.index_select(0,gather) : at::Tensor{}};
      ids=ids.index_select(0,gather);
      if(hashes.defined())hashes=hashes.index_select(0,gather);
      if(!dspark_layers_.empty())deepseek_v41_select_auxiliary_rows(auxiliary,gather);
      positions=tail_positions;tail=true;
    }
    auto layer_hash=hash_layers_[l]<0?at::Tensor{}:hashes.select(1,hash_layers_[l]);
    std::function<void(const at::Tensor&)> capture;
    const auto feature=std::find(dspark_layers_.begin(),dspark_layers_.end(),static_cast<std::int64_t>(l));
    if(feature!=dspark_layers_.end())capture=[&,index=feature-dspark_layers_.begin()](const at::Tensor& residual) {
      auto& out=auxiliary[index];out=at::empty({residual.size(0),residual.size(2)},residual.options());
      ops_->mhc_stream_mean(residual,out);
    };
    state=layers_[l]->forward(std::move(state),ids,layer_hash,
        [this,l,tail,&positions](const at::Tensor& x) {
          return attention_->forward_low_ratio_layer_prefill_graph(l,x,positions,tail);
        },call,capture,ForwardMode::EXTEND);
  }
  std::vector<at::Tensor> out{deepseek_hc_final_norm(*kernels_,*ops_,state,norm_,eps_)};
  out.insert(out.end(),auxiliary.begin(),auxiliary.end());
  return out;
}

std::vector<at::Tensor> DeepseekV41ExecutableModel::prefill_tail_break(const std::vector<at::Tensor>& t,
    std::size_t late_start,bool pre,bool hashed,const std::vector<std::size_t>& slots) {
  const auto tail=prefill_tail_live_;
  if(!tail || !prefill_batch_live_ || t.size()!=3+pre+hashed+slots.size())
    throw std::logic_error("V4.1 prefill graph tail break has no live metadata");
  std::size_t next=0;
  const auto residual=t[next++],bucket_ids=t[next++],gather=t[next++];
  const auto padded=bucket_ids.size(0),n=tail->positions.numel();
  if(n<=0 || n>padded || gather.size(0)!=padded)
    throw std::logic_error("V4.1 prefill graph tail rows exceed the bucket");
  // The live tail rows lead the bucket's gather input (pad_rows).
  const auto rows=gather.narrow(0,0,n);
  DeepseekHcState state{residual.index_select(0,rows),{}};
  if(pre)state.pre=t[next++].index_select(0,rows);
  const auto hashes=hashed?t[next++].index_select(0,rows):at::Tensor{};
  const auto ids=bucket_ids.index_select(0,rows);
  std::vector<at::Tensor> auxiliary(dspark_layers_.size());
  for(const auto slot:slots)auxiliary.at(slot)=t[next++].index_select(0,rows);
  // As the eager forward's enter_late_layer_tail: the late layers read the
  // tail metadata.
  attention_->forward_metadata=tail;
  // The bucket's graph, unless the prefill graphs are capturing (their
  // warmups and recording run this break eagerly) or the break's inputs differ
  // from the captured layout.
  const auto& layout=tail_layout_;
  const auto bucket=tail_graph_rows(n);
  if(bucket && !BreakableCudaGraph::active() && layout && layout->has_pre==pre && layout->hashed==hashed &&
     trailing(state.residual)==layout->residual && (!pre || trailing(state.pre)==layout->pre) &&
     (!hashed || trailing(hashes)==layout->hashes)) {
    std::vector<at::Tensor> in{pad_rows(state.residual,*bucket),pad_rows(ids,*bucket),
        pad_rows(tail->positions,*bucket)};
    if(pre)in.push_back(pad_rows(state.pre,*bucket));
    if(hashed)in.push_back(pad_rows(hashes,*bucket));
    const auto result=run_tail_graph(std::move(in),pre,hashed);
    std::vector<at::Tensor> out{pad_rows(result.at(0).narrow(0,0,n),padded)};
    std::size_t late=1;
    for(std::size_t i=0;i<dspark_layers_.size();++i) {
      if(dspark_layers_[i]>=static_cast<std::int64_t>(late_start))auxiliary[i]=result.at(late++).narrow(0,0,n);
      if(!auxiliary[i].defined())throw std::logic_error("V4.1 prefill graph tail break lost an auxiliary feature");
      out.push_back(pad_rows(auxiliary[i],padded));
    }
    return out;
  }
  auto& batch=*prefill_batch_live_;
  const DeepseekV4LayerCall call(all_reduce_);
  for(std::size_t l=late_start;l<layers_.size();++l) {
    auto layer_hash=hash_layers_[l]<0?at::Tensor{}:hashes.select(1,hash_layers_[l]);
    std::function<void(const at::Tensor&)> capture;
    const auto feature=std::find(dspark_layers_.begin(),dspark_layers_.end(),static_cast<std::int64_t>(l));
    if(feature!=dspark_layers_.end())capture=[&,index=feature-dspark_layers_.begin()](const at::Tensor& r) {
      auto& out=auxiliary[index];out=at::empty({r.size(0),r.size(2)},r.options());
      ops_->mhc_stream_mean(r,out);
    };
    state=layers_[l]->forward(std::move(state),ids,layer_hash,
        [this,l,&batch](const at::Tensor& x) {
          return attention_->forward_low_ratio_layer(static_cast<std::int64_t>(l),x,batch);
        },call,capture,ForwardMode::EXTEND);
  }
  std::vector<at::Tensor> out{pad_rows(deepseek_hc_final_norm(*kernels_,*ops_,state,norm_,eps_),padded)};
  for(const auto& feature:auxiliary) {
    if(!feature.defined())throw std::logic_error("V4.1 prefill graph tail break lost an auxiliary feature");
    out.push_back(pad_rows(feature,padded));
  }
  return out;
}

std::optional<std::int64_t> DeepseekV41ExecutableModel::tail_graph_rows(std::int64_t rows) const {
  if(!tail_graphs_ || tail_graph_max_rows_<=0 || rows<=0 || rows>tail_graph_max_rows_)return std::nullopt;
  return (rows+tail_graph_step_-1)/tail_graph_step_*tail_graph_step_;
}

std::vector<at::Tensor> DeepseekV41ExecutableModel::tail_graph_body(const std::vector<at::Tensor>& in,
    bool pre,bool hashed) {
  // The late layers over the bucket's rows; each attention is an eager break
  // on the bound live tail metadata.
  std::size_t next=0;
  DeepseekHcState state{in.at(next++),{}};
  const auto ids=in.at(next++),positions=in.at(next++);
  if(pre)state.pre=in.at(next++);
  const auto hashes=hashed?in.at(next++):at::Tensor{};
  if(next!=in.size())throw std::logic_error("V4.1 tail graph input layout changed");
  const auto late_start=attention_->late_layer_start();
  std::vector<at::Tensor> auxiliary(dspark_layers_.size());
  const DeepseekV4LayerCall call(all_reduce_);
  for(std::size_t l=static_cast<std::size_t>(late_start);l<layers_.size();++l) {
    auto layer_hash=hash_layers_[l]<0?at::Tensor{}:hashes.select(1,hash_layers_[l]);
    std::function<void(const at::Tensor&)> capture;
    const auto feature=std::find(dspark_layers_.begin(),dspark_layers_.end(),static_cast<std::int64_t>(l));
    if(feature!=dspark_layers_.end())capture=[&,index=feature-dspark_layers_.begin()](const at::Tensor& r) {
      auto& out=auxiliary[index];out=at::empty({r.size(0),r.size(2)},r.options());
      ops_->mhc_stream_mean(r,out);
    };
    state=layers_[l]->forward(std::move(state),ids,layer_hash,
        [this,l,&positions](const at::Tensor& x) {
          return attention_->forward_low_ratio_layer_prefill_graph(static_cast<std::int64_t>(l),x,positions,true);
        },call,capture,ForwardMode::EXTEND);
  }
  std::vector<at::Tensor> out{deepseek_hc_final_norm(*kernels_,*ops_,state,norm_,eps_)};
  for(std::size_t i=0;i<dspark_layers_.size();++i)
    if(dspark_layers_[i]>=late_start) {
      if(!auxiliary[i].defined())throw std::logic_error("V4.1 tail graph lost an auxiliary feature");
      out.push_back(auxiliary[i]);
    }
  return out;
}

std::vector<at::Tensor> DeepseekV41ExecutableModel::run_tail_graph(std::vector<at::Tensor> inputs,
    bool pre,bool hashed) {
  // Shapes outside the startup capture are rejected by the graph.
  return tail_graphs_->run(inputs,
      [this,pre,hashed](const BreakableCudaGraph::Tensors& in) { return tail_graph_body(in,pre,hashed); },
      [this](const std::function<void()>& capture) {
        auto collectives=prefill_runner_->graph_capture();capture();collectives.finish();
      },tail_graph_max_rows_<=0);
}

void DeepseekV41ExecutableModel::capture_tail_graphs() {
  // After a failed prefill capture the runner reports no buckets; the tail
  // graphs then stay uncaptured and the tail break runs eagerly.
  if(!tail_graphs_ || tail_graph_max_rows_>0 || !prefill_graph_runner_ ||
     prefill_graph_runner_->captured_num_tokens().empty())return;
  if(!tail_layout_)throw std::logic_error("V4.1 tail graphs: no prefill bucket reached the tail break");
  // One dummy request of one window on the reserved padding row 0, as the
  // prefill buckets capture; its tail is every row. Each bucket replays the
  // late layers over its rows with that live tail.
  const auto live=tail_graph_step_;
  ScheduleBatch schedule;
  schedule.forward_mode=ForwardMode::EXTEND;
  schedule.input_ids.assign(live,1);
  schedule.req_pool_indices={0};
  schedule.seq_lens={live};
  schedule.out_cache_loc.assign(live,0);
  schedule.extend_seq_lens=std::vector<std::int32_t>{static_cast<std::int32_t>(live)};
  schedule.extend_prefix_lens=std::vector<std::int32_t>{0};
  auto b=ForwardBatch::init_new(schedule,prefill_runner_->device());
  const std::vector<std::int64_t> extend{live},lengths{live};
  auto full=std::make_shared<DSV4LowRatioMetadata>(attention_->prepare(b.positions,b.req_pool_indices,
      b.out_cache_loc,table_,mapping_,lengths,extend,false));
  full->whole_extend=deepseek_v41_late_layer_whole_extend(full->extend_lengths,false,!dspark_layers_.empty());
  auto [rows,planned]=attention_->prepare_tail(*full,full->request_slots,full->full_to_swa,full->whole_extend);
  planned.tail_rows=std::move(rows);
  auto tail=std::make_shared<DSV4LowRatioMetadata>(std::move(planned));
  ForwardContextScope context({*attention_});
  {
    struct RestoreInput {
      ForwardBatch& batch;std::shared_ptr<AttentionSpecInput> saved;
      ~RestoreInput() {batch.spec_info=std::move(saved);}
    } restore{b,b.spec_info};
    auto input=std::make_shared<DSV4LowRatioInput>();input->metadata=full;
    b.spec_info=input;attention_->init_forward_metadata(b);
  }
  attention_->bind_prefill_graph({full,tail,&b});
  attention_->forward_metadata=tail;
  const auto& layout=*tail_layout_;
  const auto max_rows=kTailGraphMaxRows-kTailGraphMaxRows%tail_graph_step_;
  try {
    for(auto r=max_rows;r>=tail_graph_step_;r-=tail_graph_step_) {
      std::vector<at::Tensor> in{at::zeros(with_rows(r,layout.residual),layout.residual_options),
          at::ones({r},layout.ids_options),pad_rows(tail->positions,r)};
      if(layout.has_pre)in.push_back(at::zeros(with_rows(r,layout.pre),layout.pre_options));
      if(layout.hashed)in.push_back(at::zeros(with_rows(r,layout.hashes),layout.hashes_options));
      (void)run_tail_graph(std::move(in),layout.has_pre,layout.hashed);
    }
  } catch(...) {
    attention_->release_prefill_graph();attention_->forward_metadata=full;
    throw;
  }
  attention_->release_prefill_graph();attention_->forward_metadata=full;
  if(history_)history_->release(0);
  tail_graph_max_rows_=max_rows;
  std::cerr<<"Capture V4.1 decoder tail graphs end. buckets="<<max_rows/tail_graph_step_
           <<" rows="<<tail_graph_step_<<".."<<max_rows<<std::endl;
}
}  // namespace qvac_grid
