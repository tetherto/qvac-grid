#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_decoder_layer.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/layers/attention/kda_prefill_graph.h"
#include <algorithm>

namespace qvac_grid {
void Glm5NextExecutableModel::release_cuda_graphs() {
  // NCCL graph nodes retain communicator registrations. Destroy every model
  // segment before ModelRunner shuts down its shared TP group.
  prefill_graph_.reset(); prefill_batch_.reset(); prefill_runner_=nullptr;
}
std::uint64_t Glm5NextExecutableModel::prefill_graph_replays() const noexcept {
  return prefill_graph_ ? prefill_graph_->replays() : 0;
}
CudaGraphInit::Prefill Glm5NextExecutableModel::prefill_graph_init(ModelRunner& runner,
    const std::vector<std::int64_t>& buckets,std::int64_t live,bool enable_hicache) {
  if(prefill_graph_ || buckets.empty() || !runner.attention_backend())
    throw std::invalid_argument("GLM prefill graph setup requires buckets and a backend");
  prefill_runner_=&runner;
  prefill_batch_=std::make_unique<ForwardBatch>();
  prefill_graph_=std::make_unique<BreakableCudaGraph>(std::vector<int>{runner.device().index()},
      [&runner] { if(auto group=runner.group()) group->barrier(); });
  if (enable_hicache)
    prefill_graph_->register_hicache_graph_events(std::make_shared<HiCacheGraphEvents>(
        pools_.kda->layer_transfer_binding(), runner.device().index(), recurrent_layer_ids_));
  CudaGraphInit::Prefill init;
  init.token_buckets=buckets;
  init.max_capture_tokens=live;
  init.supports_input_embeds=true;
  // Captured KDA tables bound the replay vote.
  init.max_batch_size = kda_prefill_graph_request_limit(pools_.requests->size());
  init.model=this;
  return init;
}
void Glm5NextExecutableModel::capture_prefill_shape(std::int64_t padded,std::int64_t live) {
  // Lease the capture row from the shared request table, as served requests do.
  prefill_runner_->begin_external_sequence(1,1,0);
  std::vector<std::int32_t> locations(live);
  for(std::int64_t i=0;i<live;++i) locations[i]=pools_.dsa->descriptor().page_size+i;
  prefill_runner_->assign_kv_locations(1,0,locations);
  ScheduleBatch schedule;
  schedule.forward_mode=ForwardMode::EXTEND; schedule.input_ids.assign(live,1);
  schedule.req_pool_indices={1}; schedule.seq_lens={live};
  schedule.out_cache_loc.assign(locations.begin(),locations.end());
  schedule.extend_seq_lens=std::vector<std::int32_t>{static_cast<std::int32_t>(live)};
  schedule.extend_prefix_lens=std::vector<std::int32_t>{0};
  auto batch=ForwardBatch::init_new(schedule,prefill_runner_->device());
  batch.prefill_cuda_graph_num_tokens=padded;
  prefill_runner_->prefill_graph_runner()->prepare_capture_batch(batch,padded);
  (void)forward_prefill_graph(batch,true);
  prefill_runner_->end_kv_sequence(1);
}
void Glm5NextExecutableModel::finish_prefill_capture() {
  reset_state(); prefill_capture_scratch_=false; *prefill_batch_=ForwardBatch{};
}
at::Tensor Glm5NextExecutableModel::forward_prefill_graph(ForwardBatch& live,bool scratch,
    AuxHiddenStateList* aux) {
  if(!prefill_graph_ || !prefill_batch_ || live.forward_mode!=ForwardMode::EXTEND ||
     live.batch_size > kda_prefill_graph_request_limit(pools_.requests->size()))
    throw std::invalid_argument("GLM prefill graph requires an initialized ordinary extend bucket within KDA table capacity");
  auto& batch=*prefill_batch_; batch=live;
  prefill_capture_scratch_=scratch;
  ForwardContextScope scope({.attn_backend = *prefill_runner_->attention_backend(), .is_prefill = true});
  get_attn_backend().init_forward_metadata(batch);
  bindings_.prepare_attention(batch,recurrent_slots_);
  const auto n=live.num_tokens(),padded=live.prefill_cuda_graph_num_tokens;
  auto ids=at::zeros({padded},live.input_ids.options()); ids.narrow(0,0,n).copy_(live.input_ids);
  auto positions=at::zeros({padded},live.positions.options()); positions.narrow(0,0,n).copy_(live.positions);
  // Every bucket captures the same embedding input, for both text and images.
  // Preserve the old zero-token lookup on padding rows; hashed image sentinels
  // never enter the vocabulary lookup. mHC expansion stays inside the graph.
  at::Tensor embeddings;
  if (live.input_embeds.defined()) {
    embeddings=live.input_embeds;
    if (padded>n) embeddings=at::cat({embeddings,bindings_.embed_tokens(
        at::zeros({padded-n},live.input_ids.options()))});
  } else embeddings=bindings_.embed_tokens(ids);
  // DFLASH capture layers are fixed before capture, so every bucket returns the
  // same auxiliary outputs after the final hidden states. The mutable live
  // batch below is reused, so retain its capture-time owners for each captured
  // shape.
  auto capture_inputs = scratch && batch.global_num_tokens_gpu.defined()
      ? std::make_shared<ForwardBatch>(batch) : nullptr;
  auto result=prefill_graph_->run({ids,positions,embeddings},[this](const auto& inputs) {
    BreakableCudaGraph::eager({},[this](const auto&) {
      if(prefill_capture_scratch_) pools_.kda->clear();
      return BreakableCudaGraph::Tensors{};
    });
    prefill_batch_->input_ids=inputs[0]; prefill_batch_->positions=inputs[1];
    prefill_batch_->input_embeds=inputs[2];
    AuxHiddenStateList captured;
    auto hidden=forward_layers(bindings_.embed(*prefill_batch_),*prefill_batch_,
        dflash_capture_ ? &captured : nullptr);
    BreakableCudaGraph::Tensors outputs{hidden};
    outputs.insert(outputs.end(),captured.values.begin(),captured.values.end());
    return outputs;
  },[this](const auto& capture) {
    auto collectives=prefill_runner_->graph_capture(); capture(); collectives.finish();
  }, true, std::move(capture_inputs));
  if (aux)
    for (std::size_t i=1;i<result.size();++i) aux->values.push_back(result[i].narrow(0,0,n));
  return result[0].narrow(0,0,n);
}
}  // namespace qvac_grid
