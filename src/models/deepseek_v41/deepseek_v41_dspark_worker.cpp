#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_worker.h"
#include "qvac_grid/models/deepseek_v4/deepseek_dspark_kernels.h"
namespace qvac_grid {
class DeepseekV41DSparkBackend final : public DSparkModelHooks {
 public:
  explicit DeepseekV41DSparkBackend(DeepseekV41TpModelWorker& target):target_(target),ops_(*target.ops_) {
    const auto& draft=target.draft_model_->draft_config();
    config_.device=target.device_;config_.gamma=draft.gamma;config_.noise_token=draft.noise_token;
    config_.vocab_size=target.info_.vocab_size;config_.rank=target.group_->rank();config_.world_size=target.group_->world_size();
    // configure_tp_shard under attention DP: the Markov vocabulary shard
    // follows the LM head, on attention TP with --enable-dp-lm-head.
    if(target.dp_attention_ && target.enable_dp_lm_head_) {
      const auto& attention=target.runner_->attention_tp_group();
      config_.rank=attention->rank();config_.world_size=attention->world_size();
    }
    // The compressed-KV (MoE) draft joins the DP MoE gather on idle shards
    // too.
    config_.draft_moe_collectives=target.dp_attention_;
    config_.random_seed=target.random_seed_;config_.sample_from_anchor=draft.sample_from_anchor;
    config_.state_slots=target.cache_->table().size(0);
    config_.cuda_graph=target.dspark_graphs_;config_.graph_batch_sizes=target.dspark_graph_batches_;
  }
  ~DeepseekV41DSparkBackend() override {target_.draft_worker_=nullptr;}
  const DSparkWorkerConfig& config() const override {return config_;}
  DSparkKernelOps& ops() override {return ops_;}
  const PackageKernels& kernels() const override {return *target_.kernels_;}
  ModelRunner& target_runner() override {return *target_.runner_;}
  ModelRunner& draft_runner() override {return target_.draft_worker_->runner();}
  std::shared_ptr<NcclGroup> group() const override {return target_.group_;}
  void validate_prefix(const SpeculativeRoundRow& row) const override {
    if(target_.cache_->length(target_.rows_.at(row.state_slot))!=row.seq_len)
      throw std::invalid_argument("V4.1 DSpark prefix differs from committed KV");
  }
  bool reserve_prefix(std::int64_t slot,std::int64_t committed,std::int64_t upper) const override {
    const auto& row=target_.rows_.at(slot);
    if(target_.cache_->length(row)!=committed)
      throw std::logic_error("V4.1 speculative host prefix is out of order");
    return upper<=target_.cache_->placed_length(row);
  }
  void prepare_draft(ForwardBatch& b) override {
    place(b);
    auto input=std::make_shared<DeepseekV41DSparkInput>();
    input->width=b.input_ids.numel()/b.batch_size;
    input->swa_locations=target_.cache_->mapping().index_select(0,b.out_cache_loc).to(at::kInt);
    const auto query=b.input_ids.numel()/b.batch_size,window=target_.info_.sliding_window_size.value();
    const auto aligned=(window+query+63)/64*64;
    input->swa_indices=at::empty({b.input_ids.numel(),aligned},b.input_ids.options().dtype(at::kInt));
    input->swa_lengths=at::empty({b.input_ids.numel()},b.input_ids.options().dtype(at::kInt));
    auto repeated=b.req_pool_indices.repeat_interleave(query);
    auto valid_from=at::zeros({target_.cache_->table().size(0)},b.input_ids.options());
    target_.ops_->build_dspark_swa_page_indices(target_.cache_->table(),target_.cache_->mapping(),
        repeated,(b.positions+1).to(at::kInt),b.out_cache_loc,valid_from,query,window,input->swa_indices,input->swa_lengths);
    b.spec_info=std::move(input);
  }
  void prepare_verify(ForwardBatch& b) override {
    // Device metadata is rebuilt in-graph; its zero-padding workspace survives
    // warmup/capture.
    auto previous=std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info);
    place(b);b.spec_info=std::make_shared<DeepseekV41VerifyInput>();target_.executable_->prepare_verify(b);
    if(previous && previous->metadata)
      std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info)->metadata->query_padding=
          std::move(previous->metadata->query_padding);
  }
  void after_graph_warmup(ForwardBatch& b) override {
    if(auto target=std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info)) {
      target->metadata->schedules={};
    }
  }
  at::Tensor draft_step_bias(const at::Tensor& previous) override {return target_.draft_model_->step_bias(previous);}
  at::Tensor gather_logits(const at::Tensor& x) override {return (*target_.draft_vocab_gather_)(x); }
  at::Tensor gather_stacked(const at::Tensor& x) override {return target_.draft_vocab_gather_->gather_stacked(x.contiguous());}
  void commit_target(ForwardBatch& b,const at::Tensor& lengths) override {
    auto input=std::dynamic_pointer_cast<DeepseekV41VerifyInput>(b.spec_info);
    if(!input)throw std::invalid_argument("V4.1 DSpark target commit requires typed verify metadata");
    target_.executable_->commit_verified(*input,lengths);
  }
  void inject_draft(const ModelRunnerOutput& out,const ForwardBatch& b,const at::Tensor& commits) override {
    // After an attention-DP prefill the token rows are restored to this
    // shard's real rows; out_cache_loc keeps the MLP-sync padding.
    auto positions=b.positions,raw=b.out_cache_loc.narrow(0,0,positions.size(0));
    if(out.logits_output.hidden_states_token_indices.defined()){
      raw=raw.index_select(0,out.logits_output.hidden_states_token_indices);
      positions=positions.index_select(0,out.logits_output.hidden_states_token_indices);
    }
    auto locations=target_.cache_->mapping().index_select(0,raw);
    if(commits.defined()) {
      const auto width=b.input_ids.numel()/b.batch_size;
      auto within=at::arange(width,b.positions.options()).unsqueeze(0)<commits.to(at::kLong).unsqueeze(1);
      locations=locations.view({b.batch_size,width}).masked_fill(~within,-1).flatten();
    }
    target_.draft_model_->inject(out.logits_output.hidden_states,locations.to(at::kInt),positions);
  }
  void commit_request(std::int64_t slot,std::int64_t length) override {target_.cache_->commit(target_.rows_.at(slot),length);}
 private:
  void place(ForwardBatch& b) {
    const auto width=b.input_ids.numel()/b.batch_size;
    b.out_cache_loc=target_.cache_->table().index({b.req_pool_indices.unsqueeze(1),b.positions.view({b.batch_size,width})}).flatten().to(at::kLong);
  }
  DeepseekV41TpModelWorker& target_;
  DeepseekDSparkKernels ops_;
  DSparkWorkerConfig config_;
};
std::unique_ptr<TpModelWorker> make_deepseek_v41_dspark_worker(std::unique_ptr<DeepseekV41TpModelWorker> target,
    std::optional<DSparkAdaptiveConfig> adaptive) {
  if(!target || !target->initial_draft_worker_)throw std::invalid_argument("V4.1 DSpark requires a loaded draft worker");
  auto hooks=std::make_unique<DeepseekV41DSparkBackend>(*target);
  auto draft=std::move(target->initial_draft_worker_);
  return std::make_unique<DSparkWorker>(std::move(target),std::move(draft),std::move(hooks),std::move(adaptive));
}
}
