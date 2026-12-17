#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/radix_attention.h"
#include <cmath>
#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_model.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include <c10/cuda/CUDAStream.h>
#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <fstream>
#include <sstream>
namespace qvac_grid {
DeepseekV41DSparkModel::DeepseekV41DSparkModel(json::Value config,std::filesystem::path checkpoint,
    const PackageKernels& kernels,DeepseekAotOps& ops,FlashMlaAot& flash,
    LinearParallelGroup tp,Reduce reduce,at::Tensor freqs,std::int64_t gamma_override,
    DeepseekV41AttentionParallel attention)
    :config_(deepseek_v41_config_defaults(normalize_deepseek_v41_config(config))),
     stage_config_(DeepseekV41DSparkConfig::from_config(config).stage_config(config)),
     draft_(DeepseekV41DSparkConfig::from_config(config)),checkpoint_(std::move(checkpoint)),
     kernels_(&kernels),ops_(&ops),flash_(&flash),tp_(tp),attention_(attention),
     reduce_(std::move(reduce)),freqs_(std::move(freqs)) {
  if(gamma_override<0)throw std::invalid_argument("DSpark gamma must be positive");
  if(gamma_override)draft_.gamma=gamma_override;
}
void DeepseekV41DSparkModel::load_weights() {
  if(parameters_)throw std::logic_error("DSpark draft weights already loaded");
  parameters_=std::make_unique<DeepseekV41Parameters>(config_,tp_,freqs_.device(),kernels_,true,
      EngramConfig{},nullptr,attention_);
  TorchCheckpoint checkpoint(checkpoint_);parameters_->load(checkpoint,*ops_);
  // post_load_weights refreshes each draft stage's compensated HC weights.
  // Select the existing package backend independently of HC stream row limits;
  // this does not bind the Blackwell-only draft HC auxiliary stream.
  bool compensated_hc=false;
  for(const auto& record:kernels_->package()->manifest().data_files())
    if(record.name=="mhc_stream_policy") {
      const auto path=kernels_->package()->artifact_path_for_data(record);
      if(sha256_file(path)!=record.sha256)
        throw std::runtime_error("draft HC backend policy SHA-256 mismatch");
      std::ifstream file(path);std::ostringstream text;text<<file.rdbuf();
      (void)deepseek_parse_hc_stream_policy(text.str(),
          kernels_->package()->manifest().upstream_commit(),true);
      compensated_hc=true;
    }
  for(std::int64_t i=0;i<static_cast<std::int64_t>(draft_.target_layers.size());++i) {
    // DSparkAttention's heads, groups and sink partition over attention TP
    // (parent TP without attention DP).
    projections_.push_back(std::make_unique<DeepseekV41MqaProjections>(*parameters_,stage_config_,*ops_,i,
        parameters_->attention_tp(),freqs_,true));
    // DSparkV4StageMixin disables boundary/cross-layer fusions, not the
    // standalone combine/norm and post kernels selected by the shared HC.
    stages_.push_back(std::make_unique<DeepseekV41DecoderLayer>(*parameters_,stage_config_,*kernels_,*ops_,
        kernels_->deep_gemm().num_sms(),i,tp_,compensated_hc));
  }
  // The selected package declares DSparkAttention's capture row envelope.
  // HC remains unbound on this package; it has a separate platform gate.
  for(const auto& record:kernels_->package()->manifest().data_files())
    if(record.name=="dspark_stream_policy") {
      const auto path=kernels_->package()->artifact_path_for_data(record);
      if(sha256_file(path)!=record.sha256)
        throw std::runtime_error("draft attention stream policy SHA-256 mismatch");
      std::ifstream file(path);std::ostringstream text;text<<file.rdbuf();
      attention_stream_policy_=deepseek_v41_parse_draft_attention_stream_policy(
          text.str(),kernels_->package()->manifest().upstream_commit(),true);
    }
  if(attention_stream_policy_.enabled())
    attention_kv_stream_=deepseek_v4_alt_stream(freqs_.get_device(),0);
}
void DeepseekV41DSparkModel::bind_shared_vocabulary(LinearBase& embedding,ParallelLMHead& head) {
  if(embedding_ || head_)throw std::logic_error("DSpark vocabulary already attached");
  embedding_=&embedding;head_=&head;
}
void DeepseekV41DSparkModel::bind_cache(DeepseekV41PoolOptions options,DeepseekV41PoolSizes sizes,at::Device device) {
  if(!swa_.empty())throw std::logic_error("DSpark cache already bound");
  page_=options.page_size;
  if(page_<=0 || sizes.swa_tokens<=0 || sizes.swa_tokens%page_ || options.kv_page_alignment<=0)
    throw std::invalid_argument("invalid DSpark SWA allocation geometry");
  const auto pages=(sizes.swa_tokens+page_-1)/page_+1;
  const auto stride=(page_*(options.head_dim+options.rope_dim+8)+options.kv_page_alignment-1)/options.kv_page_alignment*options.kv_page_alignment;
  for(std::size_t i=0;i<draft_.target_layers.size();++i)swa_.push_back(at::zeros({pages,stride},at::TensorOptions().device(device).dtype(at::kByte)));
}
std::vector<DevicePoolInfo> DeepseekV41DSparkModel::get_device_pool_infos() const {
  if(swa_.empty())throw std::logic_error("DSpark cache is not bound");
  std::vector<std::int64_t> stages;
  for(std::size_t i=0;i<swa_.size();++i)stages.push_back(static_cast<std::int64_t>(i));
  std::vector<DevicePoolInfo> result;
  result.push_back({"swa","swa",std::move(stages),PagedBufferInfo::from_buffers(swa_,page_,"v4")});
  return result;
}
at::Tensor DeepseekV41DSparkModel::project_target_hidden(const at::Tensor& hidden) {
  if(!parameters_ || hidden.dim()!=2 || hidden.size(1)!=config_.at("hidden_size").integer()*static_cast<std::int64_t>(draft_.target_layers.size()))
    throw std::invalid_argument("DSpark target hidden features have wrong stage geometry");
  return qvac_grid::rms_norm(ops_->kernels(), parameters_->linear("model.layers.0.main_proj").forward(hidden),
      parameters_->tensor("model.layers.0.main_norm.weight"),config_.at("rms_norm_eps").number());
}
void DeepseekV41DSparkModel::inject(const at::Tensor& hidden,const at::Tensor& locations,const at::Tensor& positions) {
  if(swa_.empty() || !parameters_)throw std::logic_error("DSpark injection requires weights and cache");
  auto projected=project_target_hidden(hidden);
  for(std::size_t i=0;i<stages_.size();++i) {
    auto& p=*projections_[i];
    ops_->kv_norm_rope_store(p.project_kv(projected),p.kv_norm_weight(),freqs_,positions,locations,
        swa_.at(i),config_.at("rms_norm_eps").number());
  }
}
void DeepseekV41DSparkModel::set_dp_attention(DeepseekV4DpAttention dp) {
  if(dp_ || !attention_.attention_tp || !dp.tp || !dp.attn_tp || !dp.kernels ||
     dp.config.topology.attn_dp_size()<=1)
    throw std::invalid_argument("V4.1 DSpark attention DP requires its draft partition, groups and kernels");
  dp_=std::move(dp);
}
ModelRunnerOutput DeepseekV41DSparkModel::forward(ForwardBatch& b,std::int64_t splits) {
  ForwardContextScope context({attention_backend_});
  // Attention DP (target layout): the stages' MoE gathers every
  // shard's MLP-synchronized rows; an IDLE shard enters only those collectives.
  std::optional<DeepseekV4LayerCall> dp_call;
  if(dp_ && b.global_num_tokens_cpu) {
    if(!b.dp_padding_mode)throw std::logic_error("V4.1 DSpark attention DP requires an MLP-synchronized batch");
    dp_call.emplace(make_deepseek_v4_dp_layer_call(b,*dp_,reduce_));
  }
  if(b.forward_mode==ForwardMode::IDLE) {
    if(splits!=1 || !dp_call || !parameters_)
      throw std::invalid_argument("V4.1 DSpark IDLE draft requires an attention-DP batch");
    for(const auto& stage:stages_)stage->forward_idle(*dp_call);
    ModelRunnerOutput out;out.state_updated=true;return out;
  }
  auto input=std::dynamic_pointer_cast<DeepseekV41DSparkInput>(b.spec_info);
  if(splits!=1 || b.forward_mode!=ForwardMode::TARGET_VERIFY || !input || !parameters_ || swa_.empty() || !embedding_ || !head_)
    throw std::invalid_argument("DSpark draft requires a prepared TARGET_VERIFY batch, shared vocabulary and draft cache");
  // The target's embedding is replicated under attention DP (enable_tp=False).
  auto hidden=embedding_->forward(b.input_ids);if(!dp_)reduce_(hidden);
  DeepseekHcState state{ops_->hc_broadcast(hidden,config_.at("hc_mult").integer()),{}};
  DeepseekV41DecodeSchedule schedule;
  for(std::size_t i=0;i<stages_.size();++i) {
    auto& proj=*projections_[i];
    state=stages_[i]->forward(std::move(state),b.input_ids,{},[&](const at::Tensor& x) {
      const auto stream=attention_stream_policy_.allows(x.size(0),get_is_capture_mode())
          ? attention_kv_stream_ : std::nullopt;
      auto q=proj.prepare_split(x,b.positions,[&](const at::Tensor& kv) {
        ops_->kv_norm_rope_store(kv,proj.kv_norm_weight(),freqs_,b.positions,input->swa_locations,
            swa_.at(i),config_.at("rms_norm_eps").number());
      },stream);
      RadixAttention layer(q.q.size(1),q.q.size(2),1.0/std::sqrt(q.q.size(2)),1,i);
      auto attention=deepseek_v41_sparse_decode(*flash_,q.q,proj.sink(),swa_.at(i),
          input->swa_indices,input->swa_lengths,page_,{},{},{},0,schedule,layer,b,nullptr,proj.padded_sink());
      return proj.project_output(attention,b.positions);
    },dp_call?*dp_call:DeepseekV4LayerCall(reduce_),{},b.forward_mode);
  }
  const auto last="model.layers."+std::to_string(stages_.size()-1);
  auto normalized=deepseek_hc_final_norm(*kernels_,*ops_,state,parameters_->tensor(last+".norm.weight"),config_.at("rms_norm_eps").number());
  ModelRunnerOutput out;out.state_updated=true;
  out.logits_output.next_token_logits=head_->logits(normalized);
  return out;
}
at::Tensor DeepseekV41DSparkModel::step_bias(const at::Tensor& previous) {
  // configure_tp_shard: markov_w2 follows the LM head's group (attention TP
  // with --enable-dp-lm-head).
  const auto& shard=attention_.enable_dp_lm_head && attention_.attention_tp ? *attention_.attention_tp : tp_;
  const auto vocab=vocab_size();
  if(vocab%shard.world_size)throw std::invalid_argument("DSpark Markov vocabulary does not divide the LM-head group");
  const auto local=vocab/shard.world_size;
  auto w1=parameters_->tensor("markov_head.markov_w1.weight");
  auto w2=parameters_->tensor("markov_head.markov_w2.weight").narrow(0,shard.rank_in_group*local,local);
  return at::linear(w1.index_select(0,previous.to(at::kLong)).to(at::kBFloat16),w2);
}
}
