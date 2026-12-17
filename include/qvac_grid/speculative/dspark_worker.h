#pragma once
#include "qvac_grid/speculative/dspark_phase_input.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/speculative/speculative_future_map.h"
#include "qvac_grid/speculative/spec_tp_sync.h"
#include "qvac_grid/speculative/adaptive_spec_params.h"

namespace qvac_grid {
// One owned host snapshot shared by the draft and verify input views.
struct DSparkRoundInputs {
  at::Tensor requests,prefixes,anchors,draft_seq_lens,verify_seq_lens;
  at::Tensor temperatures,prefix_lens,draft_extend_lens,verify_extend_lens,greedy;
};
DSparkRoundInputs make_dspark_round_inputs(
    const std::vector<std::int64_t>& slots,const std::vector<std::int64_t>& prefixes,
    const std::vector<std::int64_t>& anchors,const std::vector<float>& temperatures,
    const std::vector<std::int64_t>& greedy,std::int64_t capacity,
    std::int64_t draft_width,std::int64_t verify_width,const at::Device& device);

// Model-neutral kernel and model contracts for DSparkWorker. Model hooks stage
// typed ForwardBatch metadata; the shared worker alone orders proposal, Markov
// sampling, verification, rejection and state commits.
struct DSparkVerifyResult {
  at::Tensor target_predict,correct_len,bonus,cap_trim_lens,commit_lens,new_seq_lens,out_tokens;
};
struct DSparkMarkovStep {
  at::Tensor base_logits,bias,temperatures,offset,logits_out;
  std::int64_t key{},step{},vocab_start{};
  // gather_logits gathers the kept step logits whole before the pick;
  // gather_stacked exchanges only the shards' per-block candidates and
  // leaves logits_out (base shape) on the shard. Same token either way.
  std::function<at::Tensor(const at::Tensor&)> gather_logits,gather_stacked;
};
class DSparkKernelOps {
 public:
  virtual ~DSparkKernelOps()=default;
  virtual at::Tensor markov_step(const DSparkMarkovStep&) const=0;
  virtual at::Tensor dspark_softmax_temp(const at::Tensor&,const at::Tensor&,std::int64_t)=0;
  virtual void apply_grammar_bitmask(at::Tensor&,const at::Tensor&)=0;
  using Sync=std::function<void(at::Tensor&)>;
  virtual DSparkVerifyResult greedy(const at::Tensor&,const at::Tensor&,const at::Tensor&,const Sync&,const at::Tensor&)=0;
  virtual DSparkVerifyResult sampled(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const Sync&)=0;
  virtual DSparkVerifyResult mixed(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const Sync&,const at::Tensor&)=0;
};
struct DSparkWorkerConfig {
  at::Device device{at::kCPU};
  // rank/world_size: the LM-head vocabulary shard (attention TP with
  // --enable-dp-lm-head).
  std::int64_t gamma{},noise_token{},vocab_size{},rank{},world_size{1},state_slots{};
  std::uint64_t random_seed{};
  bool sample_from_anchor{true};
  bool cuda_graph{};
  // The draft has MoE layers: they join the DP gather/scatter, so an idle shard
  // runs an IDLE draft forward too.
  bool draft_moe_collectives{};
  std::vector<std::int64_t> graph_batch_sizes;
};
// Cost-adaptive mode only: acceptance-adaptive mode refuses DSpark. Here steps
// count draft tokens (gamma), rather than draft model forwards.
struct DSparkAdaptiveConfig {
  std::filesystem::path config;
  std::int64_t initial_steps{};
  std::optional<SpeculativeCostTable> costs;
};
class DSparkModelHooks {
 public:
  virtual ~DSparkModelHooks()=default;
  virtual const DSparkWorkerConfig& config() const=0;
  virtual DSparkKernelOps& ops()=0;
  virtual const PackageKernels& kernels() const=0;
  virtual ModelRunner& target_runner()=0;
  virtual ModelRunner& draft_runner()=0;
  virtual std::shared_ptr<NcclGroup> group() const=0;
  virtual void validate_prefix(const SpeculativeRoundRow&) const=0;
  virtual bool reserve_prefix(std::int64_t slot,std::int64_t committed,std::int64_t upper) const=0;
  virtual void prepare_draft(ForwardBatch&)=0;
  virtual void prepare_verify(ForwardBatch&)=0;
  virtual void after_graph_warmup(ForwardBatch&) {}
  virtual at::Tensor draft_step_bias(const at::Tensor&)=0;
  virtual at::Tensor gather_logits(const at::Tensor&)=0;
  // VocabGather.gather_stacked: [rows, cols] -> rank-major [world * rows, cols]
  // over the LM-head vocabulary group (config().world_size ranks).
  virtual at::Tensor gather_stacked(const at::Tensor& x) {
    const auto world=config().world_size;
    if(world<=1)return x;
    return gather_logits(x.contiguous()).view({x.size(0),world,x.size(1)}).transpose(0,1)
        .contiguous().view({world*x.size(0),x.size(1)});
  }
  virtual void commit_target(ForwardBatch&,const at::Tensor&)=0;
  virtual void inject_draft(const ModelRunnerOutput&,const ForwardBatch&,const at::Tensor& = {})=0;
  virtual void commit_request(std::int64_t slot,std::int64_t length)=0;
};

class DSparkWorker final : public TpModelWorker, private AdaptiveSpecWorker {
 public:
  RequestToTokenPool& request_to_token_pool() override { return target_->request_to_token_pool(); }
  void clear_cache_pool() override { target_->clear_cache_pool(); draft_->runner().reset_state(); }
  // The memory pools are the target's; the target packs its DSpark draft pool.
  HiCacheDevicePools get_hicache_device_pools() const override { return target_->get_hicache_device_pools(); }
  DSparkWorker(std::unique_ptr<TpModelWorker> target,std::unique_ptr<DraftTpModelWorker> draft,
               std::unique_ptr<DSparkModelHooks> hooks,
               std::optional<DSparkAdaptiveConfig> adaptive = std::nullopt);
  ~DSparkWorker() override;
  const Info& info() const noexcept override {return info_;}
  void set_device_timer(std::shared_ptr<DeviceTimer> timer) override;
  ModelRunnerOutput forward(ForwardBatch&) override;
  // DP attention: the target's hooks.
  bool supports_dp_attention() const noexcept override {return target_ && target_->supports_dp_attention();}
  bool require_mlp_tp_gather() const noexcept override {return !target_ || target_->require_mlp_tp_gather();}
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override {return target_->dp_attention_device_exchange();}
  void set_dp_attention_cpu_exchange(MLPSyncBatchInfo::Exchange e) override {if(target_)target_->set_dp_attention_cpu_exchange(std::move(e));}
  const PrefillCudaGraphRunner* prefill_cuda_graph_runner() const noexcept override {return target_?target_->prefill_cuda_graph_runner():nullptr;}
  // DSpark on an MLP-synchronized batch (attention DP).
  bool supports_dp_speculation() const noexcept override;
  void set_speculative_dp_step(SpeculativeDpStep) override;
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& x,const SamplingBatchInfo& s) override {return target_->launch_sample(x,s);}
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override {return target_->collect_sample(p);}
  void begin_external_sequence(std::int64_t s,std::int64_t r,std::int64_t p) override {target_->begin_external_sequence(s,r,p);}
  void assign_kv_locations(std::int64_t s,std::int64_t p,std::span<const std::int32_t> x) override {target_->assign_kv_locations(s,p,x);}
  void assign_kv_locations_batch(std::span<const KvLocationWrite> x) override {target_->assign_kv_locations_batch(x);}
  void end_kv_sequence(std::int64_t s) override {end_speculative_sequence(s);target_->end_kv_sequence(s);}
  std::int64_t kv_sequence_length(std::int64_t s) const override {return target_->kv_sequence_length(s);}
  std::int64_t kv_page_table_entries() const override {return target_->kv_page_table_entries();}
  void copy_recurrent_slot(std::int64_t a,std::int64_t b) override {target_->copy_recurrent_slot(a,b);}
  void clear_recurrent_slot(std::int64_t s) override {target_->clear_recurrent_slot(s);}
  void sync_kv_mapping(const SwaMappingUpdate& update, std::span<const std::int64_t> mapping) override {
    target_->sync_kv_mapping(update, mapping);
  }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t> s,std::span<const std::int64_t> p,std::span<const std::int64_t> t,std::span<const std::int64_t> r,const SamplingBatchInfo* m) override {return target_->launch_decode_step(s,p,t,r,m);}
  void sample_decode_step(DecodeStep& s,const SamplingBatchInfo& m) override {target_->sample_decode_step(s,m);}
  std::vector<SampledToken> collect_decode_step(DecodeStep& s) override {return target_->collect_decode_step(s);}
  std::int64_t max_decode_step_batch() const override {return target_->max_decode_step_batch();}
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>,std::size_t,std::span<const std::int64_t>,std::int64_t) override;
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>,std::size_t,std::span<const std::int64_t>,std::int64_t,const SamplingBatchInfo*,const std::function<void()>&) override;
  std::vector<SpeculativeModelOutput> peek_speculative_step(const SpeculativeStep&,std::span<const SpeculativeDecodeRequest>) override;
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,std::span<const SpeculativeDecodeRequest>) override;
  std::int64_t max_speculative_step_batch() const override {return static_cast<std::int64_t>(info_.max_running_requests);}
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(std::span<const SpeculativeDecodeRequest>,std::size_t,std::span<const std::int64_t>,std::int64_t) override;
  void extend_speculative_sequence(std::int64_t,std::int64_t,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,bool) override;
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest>) override;
  void end_speculative_sequence(std::int64_t) override;
  void draft_extend_for_prefill(std::span<const std::int64_t>) override {}
  void truncate_kv_sequence(std::int64_t s,std::int64_t n) override {target_->truncate_kv_sequence(s,n);}
  SpeculativeRoundOutput speculative_round(std::span<const SpeculativeRoundRow>,const SamplingBatchInfo&,std::int64_t) override;
  DecodeGraphState decode_cuda_graph_state() const override;
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey& k) const override;
  void invalidate_decode_cuda_graphs() override;
  bool flashinfer_allreduce_enabled() const override {return target_->flashinfer_allreduce_enabled();}
  std::uint64_t flashinfer_allreduce_calls() const override {return target_->flashinfer_allreduce_calls();}
  void shutdown_collectives() override;
 private:
  struct DeviceRound {
    DSparkVerifyResult accepted;
    at::Tensor logprobs,top_values,top_indices;
  };
  DeviceRound compute_round(std::span<const SpeculativeRoundRow>,const SamplingBatchInfo&,
      const at::Tensor& prefixes={},const at::Tensor& anchors={},const std::function<void()>& grammar_barrier={});
  struct Session {bool active{};std::int64_t host_base{},in_flight{};};
  std::pair<at::Tensor,at::Tensor> propose(const at::Tensor&,const at::Tensor&,const at::Tensor&);
  // [batch, gamma, vocab] step logits from propose's per-shard ones.
  at::Tensor full_step_logits(const at::Tensor&);
  // SpecTpSync.sync: every rank takes rank 0's values.
  void synchronize(at::Tensor&) const;
  // Only at the sites SGLANG_SPEC_TP_SYNC selects.
  void synchronize(at::Tensor&, SpecTpSyncSite) const;
  void release_graphs();
  void capture_graphs();
  std::int64_t speculative_num_steps() const override { return active_steps_; }
  void build_adaptive_runtime_state(std::int64_t,std::int64_t,
      const std::optional<std::vector<std::int64_t>>&) override;
  void apply_runtime_state(std::int64_t) override;
  SpeculativeCostTable measure_costs(const std::vector<std::int64_t>&);
  void complete_adaptive_round(std::span<const std::int64_t>,std::int64_t);
  std::int64_t graph_batch(SpeculativeCudaGraphRunner::Phase,std::int64_t) const;
  // The bucket every shard replays this round, or nullopt (all eager).
  std::optional<std::int64_t> dp_graph_bucket(SpeculativeCudaGraphRunner::Phase) const;
  bool replays_graph(SpeculativeCudaGraphRunner::Phase,std::int64_t) const;
  std::int64_t dp_eager_rows(SpeculativeCudaGraphRunner::Phase,std::int64_t live) const;
  void idle_round();
  std::pair<ModelRunnerOutput,ForwardBatch*> run_phase(SpeculativeCudaGraphRunner::Phase,ForwardBatch&,const at::Tensor& step_temperatures = {},std::int64_t greedy_commit_rows = 0);
  std::unique_ptr<TpModelWorker> target_;
  std::unique_ptr<DraftTpModelWorker> draft_;
  std::unique_ptr<DSparkModelHooks> hooks_;
  Info info_;
  std::unique_ptr<SpeculativeFutureMap> future_;
  std::vector<Session> sessions_;
  std::array<std::vector<std::int64_t>,2> pending_slots_;
  std::array<std::int64_t,2> pending_steps_{};
  std::int64_t active_steps_{};
  std::vector<std::int64_t> active_graph_batches_;
  std::map<std::int64_t,std::vector<std::int64_t>> graph_batches_by_step_;
  std::unique_ptr<AdaptiveController> adaptive_;
  std::int64_t noise_key_{};
  at::Tensor noise_offset_;
  at::Tensor block_positions_;
  std::uint64_t graph_replays_{};
  std::optional<SpeculativeDpStep> dp_step_;
  // The synchronized counts of the round being launched (null outside DP).
  const SpeculativeDpStep* round_dp_{};
  std::int64_t idle_width_{};
};
}
