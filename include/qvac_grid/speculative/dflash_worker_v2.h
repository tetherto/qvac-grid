#pragma once
#include "qvac_grid/speculative/dflash_model_hooks.h"
#include "qvac_grid/mem_cache/kv/router.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/model_executor/model_runner_output.h"
#include "qvac_grid/managers/generation_batch_result.h"
#include "qvac_grid/speculative/dflash_info_v2.h"
#include "qvac_grid/speculative/dflash_info.h"
#include "qvac_grid/speculative/dflash_verify.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/layers/linear/linear.h"
#include <array>
#include <functional>
#include <filesystem>
#include <span>

namespace qvac_grid {
struct CudaGraphInit;
class AttentionBackend;
class ModelRunner;
class PagedAttentionPlan;
class DraftTpModelWorker;
class Tokenizer;
class AotKernelPackage;
class NcclGroup;
class SpecTpSync;
class SpeculativeFutureMap;
struct ServerArgs;
struct DraftModelOptions;
// Resolved graph/platform facts that decide whether the draft captures CUDA
// graphs. No new server knobs.
struct DFlashDraftGraphConfig {
  bool capture_decode_cuda_graph = false;
  bool platform_out_of_tree = false, platform_graph_capture = true;
  bool target_dp_enabled = false, is_cuda = true, is_npu = false;
  bool single_rank_draft = false;
  std::int64_t target_tp_rank = 0;
  std::string platform_name;
};
// Only eligible captures probe available memory.
bool dflash_draft_graph_capture(const DFlashDraftGraphConfig&,
    const std::function<double()>& available_memory_gb,
    const std::function<void(const std::string&)>& warning);
// Why the selector stays eager; empty means capture. The optional setting
// (SGLANG_DFLASH_EAGER_DRAFT_SAMPLER) keeps an absent value distinct from an
// invalid one, which warns.
std::string dflash_selector_capture_reason(const std::optional<std::string>& eager_setting,
    std::int64_t block_size, bool has_head, bool head_supported,
    const std::function<void(const std::string&)>& warning);
// Resolved startup values, not new flags. Worker resolves the checkpoint's
// mask against the borrowed target tokenizer; the configurator owns capacities.
struct DFlashWorkerStartup {
  std::optional<std::filesystem::path> draft_model_path;
  std::string mask_token = "<|MASK|>";
  std::optional<std::int64_t> mask_token_id;
  Tokenizer* target_tokenizer = nullptr;
  std::int64_t max_position_hint = 0, block_size = 0;
  std::optional<std::int64_t> draft_window_size;
  std::int64_t draft_compact_page_size = 1;
  bool use_quant_head = false;
  bool block_verification = false;
  std::function<at::Tensor(const at::Tensor&)> gather_candidates;
};
// Borrowed resolved sampling tensors from SamplingBatchInfo.
struct DFlashSelectorSamplingInfo {
  at::Tensor temperatures, top_ks;
  bool is_all_greedy = true;
};
struct DFlashSelectorOutput {
  at::Tensor tokens, candidate_ids, q_rows;
};
// Resolved sampling-owned probabilities and random draws, borrowed only for
// this call. Target probabilities are built outside the kernel.
struct DFlashSelectorSamplingKernelInput {
  at::Tensor target_probs, uniforms, final_uniforms;
  bool block_verification = false;
};
std::pair<at::Tensor, at::Tensor> dflash_selector_lattice(DFlashSelectorHooks&,
    const at::Tensor& pred_hidden, const at::Tensor& anchor_token_ids);
// Owned by the worker and called by the existing draft graph runner after
// model.forward. Addresses stay fixed until destruction.
class SelectorDraftSampler final {
 public:
  SelectorDraftSampler(DFlashSelectorHooks&, std::int64_t block_size,
      std::int64_t max_bs, at::Device, bool sampling_enabled);
  void stage_sampling_params(std::int64_t bs, const DFlashSelectorSamplingInfo*);
  void operator()(const at::Tensor& hidden_states, const at::Tensor& input_ids);
  at::Tensor out, temperatures, greedy_mask, uniforms, candidate_out, q_out;
 private:
  DFlashSelectorHooks& model_;
  std::int64_t block_size_;
  bool sampling_enabled_;
};
struct DFlashAcceptOutput {
  at::Tensor accept_len, commit_lens, bonus, out_tokens, new_seq_lens;
};
// Physical locations are resolved by the iteration-ID owner. Cache-load waits
// precede dispatch; no virtual IDs or cache-controller ownership escape here.
struct DFlashPrefillInput {
  at::Tensor draft_cache_locs, swa_cache_locs;
  std::function<void(at::Tensor&)> sync_target_ids;
  std::function<void(const at::Tensor&)> on_publish;
};
struct DFlashPrefillCompletionInput : DFlashPrefillInput {
  at::Tensor next_token_ids;
};
struct DFlashPrefillCompletionOutput {
  ModelRunnerOutput target_output;
  at::Tensor next_token_ids, new_seq_lens;
  DFlashDraftInputV2 next_draft_input;
  // Normal target sampling lifetime, collected by the caller after device
  // publication/context writes. Empty for completion-only component calls.
  std::unique_ptr<Sampler::Pending> pending_sample;
};
// Target output completion, before the existing scheduler relay takes ownership.
// Inputs are borrowed from the current iteration; no allocation or graph owner.
struct DFlashVerifyCompletionInput {
  at::Tensor candidates, prefix_lens, positions, draft_cache_locs, swa_cache_locs;
  at::Tensor target_predict, req_pool_indices, mamba_track_indices;
  AttentionBackend* target_attention_backend = nullptr;
  bool need_mamba_verify_commit = false;
  std::int64_t mamba_track_interval = 0;
  const DFlashVerifySamplingInfo* sampling_info = nullptr;
  std::function<void(at::Tensor&)> apply_grammar_mask, sync_target_predict;
  std::function<void(const at::Tensor&)> on_publish;
};
struct DFlashVerifyCompletionOutput {
  ModelRunnerOutput target_output;
  DFlashAcceptOutput acceptance;
  DFlashDraftInputV2 next_draft_input;
};
struct DFlashDraftBlock {
  at::Tensor ids, positions, verify_cache_locs, tokens, end, seq_lens_cpu;
};
// Borrowed inputs to the draft section of forward_batch_generation. Host bounds
// are deliberately separate from committed device lengths. Embedding
// lookup/scaling and physical ID translation remain at their existing owners.
struct DFlashDraftForwardInput {
  DFlashDraftBlock block;
  at::Tensor input_embeds, prefix_lens, req_pool_indices;
  at::Tensor batch_seq_lens_cpu, nxt_kv_lens_cpu;
  std::optional<std::int64_t> nxt_kv_lens_sum;
  std::span<const std::int64_t> allocated_lens;
  at::Tensor target_req_to_token, full_to_swa;
  bool use_compact_draft_cache = false;
  bool can_run_decode_cuda_graph = false;
  bool enable_num_token_non_padded = false;
  bool full_window = false;  // every row already holds a full draft window
};
struct DFlashDraftForwardOutput {
  at::Tensor hidden_states, draft_tokens, candidate_ids, q_rows;
};
// Resolved inputs for the eager, nonempty selector decode branch. The
// request table already contains physical locations reserved by the caller.
// Sampling/grammar, recurrent tracking and TP publication keep their owners.
struct DFlashDecodeInput {
  double noise_embed_scale = 1.0;
  std::span<const std::int64_t> allocated_lens;
  at::Tensor full_to_swa, mamba_track_indices;
  std::int64_t mamba_track_interval = 0;
  const DFlashVerifySamplingInfo* sampling_info = nullptr;
  // The worker stages this batch's proposal tree before target verify, then
  // advances the preceding batch's matchers before building its own mask.
  std::span<TokenConstraint *const> grammars;
  std::function<void()> grammar_barrier;
  bool full_draft_window = false;
  std::function<void(ForwardBatch&)> prepare_mamba_track;
  std::function<void(at::Tensor&)> apply_grammar_mask, sync_target_predict;
  std::function<void(const at::Tensor&)> on_publish;
};
// Native preparation/iteration-ID owners resolve these before dispatch. The
// cache wait and topology are borrowed runtime facts, not new server options.
struct DFlashGenerationInput {
  DFlashPrefillInput prefill;
  DFlashDecodeInput decode;
  std::function<void()> wait_for_fused_hicache_load;
  bool attn_dp_enabled = false;
};
// The DFLASH draft's TP group (SINGLE_GROUP layout): the draft partitions and
// reduces over the attention-TP group under attention DP (shard-local,
// independent of idle peers), else over the target's TP group exactly as
// without DP. The group is bound through the linear layers' communicator rather
// than a second process TP group.
LinearParallelGroup dflash_draft_tp_group(const std::shared_ptr<NcclGroup>& tp_group,
    const std::shared_ptr<NcclGroup>& attention_tp_group, bool attention_dp);
// Single-rank drafts choose replay from the local and synchronized request counts.
bool dflash_dp_draft_graph_eligible(const SpeculativeDpStep&, std::int64_t local_requests,
    std::int64_t shard_capacity);
// Target verify requires a common vote across the attention shards.
bool dflash_dp_verify_graph_vote(const SpeculativeDpStep&, bool is_extend_in_batch = false,
    bool supports_idle_verify = false);
// Idle-shard verify: DFlashVerifyInput(empty, width=block) prepared on an empty
// IDLE batch, forced eager. No draft, embedding or head runs.
ForwardBatch dflash_idle_verify_batch(at::Device, std::int64_t block_size);
std::pair<at::Tensor, at::Tensor> dflash_commit_accept(const at::Tensor& candidates,
    const at::Tensor& accept_len, const at::Tensor& bonus_tokens);
at::Tensor dflash_chain_accept_indices(const at::Tensor& commit_lens, std::int64_t block_size);
// Serving ownership: the worker wraps its target worker and delegates target
// state to it, while its own alloc_memory_pool, init_attention_backends and
// init_cuda_graphs are the draft phases the scheduler runs after the target's.
// Component constructors borrow a target runner that must outlive this worker
// and its graphs.
class DFlashWorkerV2 final : public TpModelWorker {
 public:
  // The worker's dispatch/result boundary. ScheduleBatch retains draft input;
  // the prepared ForwardBatch retains device/attention metadata. The result
  // carries next state without replacing the running batch before collection.
  GenerationBatchResult forward_batch_generation(ScheduleBatch&,
      const ForwardBatch&, const SamplingBatchInfo&, Sampler&,
      const DFlashGenerationInput&);
  // Builds the draft TP worker. ServerArgs have already passed the launch hook;
  // linear dtype/quantization and package selection are resolved load_model
  // resources. Target context, group, vocabulary and capacities come from the
  // target runner, never the draft checkpoint or caller.
  DFlashWorkerV2(const PackageKernels&, ModelRunner& target, const ServerArgs&,
      const AotKernelPackage&, DraftModelOptions, Tokenizer* = nullptr,
      bool use_quant_head = false,
      std::function<at::Tensor(const at::Tensor&)> gather_candidates = {});
  // Owns a plain draft worker, borrows the target runner. The draft factory has
  // constructed its model but has not loaded its weights.
  DFlashWorkerV2(const PackageKernels&, ModelRunner& target,
      std::unique_ptr<DraftTpModelWorker>, const DFlashWorkerStartup&);
  // Serving: owns the staged target worker (weights loaded, no pools yet).
  DFlashWorkerV2(std::unique_ptr<TpModelWorker> target, const PackageKernels&,
      const ServerArgs&, const AotKernelPackage&, DraftModelOptions, Tokenizer* = nullptr);
  ~DFlashWorkerV2() override;
  void alloc_memory_pool() override;
  void init_attention_backends() override;
  using TpModelWorker::init_cuda_graphs;
  bool can_capture_draft_cuda_graph(const DFlashDraftGraphConfig&) const;
  CudaGraphInit target_cuda_graph_init(std::vector<std::int64_t> batch_sizes);
  void init_cuda_graphs(const DFlashDraftGraphConfig&,
      std::vector<std::int64_t> batch_sizes, bool sampling_enabled);
  // Admitted selector branch of init_cuda_graphs, before bucket capture.
  // max_bs and sampling_enabled are resolved graph/backend settings.
  void init_selector_capture_tail(std::int64_t max_bs, bool sampling_enabled);
  bool maybe_init_selector_capture_tail(std::int64_t max_bs, bool sampling_enabled);
  SelectorDraftSampler* draft_sampler() const { return draft_sampler_.get(); }
  bool needs_mamba_verify_commit() const { return need_mamba_verify_commit_; }
  DraftTpModelWorker& draft_worker() const;
  ModelRunner& draft_model_runner() const;
  // The scheduler's overlap setup queries every backend touched by this worker.
  // Runner-owned pointers remain valid through the worker's lifetime.
  std::array<AttentionBackend*, 2> spec_v2_attn_backends() const;
  DFlashSelectorHooks* selector() const;
  std::int64_t mask_token_id() const { return mask_token_id_; }
  // The greedy selector decode branch of forward_batch_generation. This uses
  // the same prepared forward/completion methods as the phase graph bodies;
  // allocation, stream relay and graph eligibility remain caller-owned.
  DFlashVerifyCompletionOutput forward_decode_greedy(const ForwardBatch&,
      const DFlashDraftInputV2&, const DFlashDecodeInput&);
  // Caller borrows resolved draft and target sampling metadata.
  DFlashVerifyCompletionOutput forward_decode_selector(const ForwardBatch&,
      const DFlashDraftInputV2&, const DFlashDecodeInput&,
      const DFlashSelectorSamplingInfo&, const SpeculativeVerifySamplingInfo&,
      Sampler&, bool block_verification = false);
  // The scheduler supplies a forward-only sampling snapshot in both overlap and
  // synchronous scheduling. Bind its parameters, grammar rows and logit bias
  // here; the lower-level overload remains a component boundary. Snapshot
  // penalties (additive/scaling) are deliberately absent from the
  // acc_linear_penalties lookup. The snapshot/matchers outlive this call.
  DFlashVerifyCompletionOutput forward_decode_batch(const ForwardBatch&,
      const DFlashDraftInputV2&, const DFlashDecodeInput&,
      const SamplingBatchInfo&, Sampler&, bool block_verification = false);
  DFlashWorkerV2(const PackageKernels&, DFlashModelHooks&, KVLayerRouter&,
      at::Device, std::int64_t max_position_hint,
      std::optional<std::int64_t> draft_window_size = std::nullopt,
      std::int64_t draft_compact_page_size = 1, std::int64_t block_size = 0);
  // The greedy branch of block acceptance. Borrowed resolved IDs take priority
  // over logits. sync is the existing rank-zero TP publication boundary.
  // Sampling/simulation and the serving caller are not wired yet.
  DFlashAcceptOutput accept_block_greedy(const at::Tensor& candidates,
      const at::Tensor& next_token_logits, const at::Tensor& prefix_lens,
      at::Tensor target_predict = {}, const std::function<void(at::Tensor&)>& sync = {});
  // Selector-sampled acceptance: shared DSpark acceptance, then rank
  // publication and the same commit helper as greedy acceptance. The kernel
  // binding is supplied by the sampling owner, never by a model adapter.
  DFlashAcceptOutput accept_block_selector(const at::Tensor& candidates,
      const at::Tensor& next_token_logits, const at::Tensor& candidate_ids,
      const at::Tensor& q_rows, const DFlashSelectorAccept&,
      const std::function<void(at::Tensor&)>& sync = {});
  DFlashAcceptOutput accept_block_selector(const at::Tensor& candidates,
      const at::Tensor& next_token_logits, const at::Tensor& candidate_ids,
      const at::Tensor& q_rows, const DFlashSelectorSamplingKernelInput&,
      const std::function<void(at::Tensor&)>& sync = {});
  // Plain/filtered sampling-acceptance dispatch. The existing sampler owns
  // probabilities and RNG; metadata and compiled operations are borrowed.
  DFlashAcceptOutput accept_block_selector_sampled(const at::Tensor& candidates,
      const at::Tensor& next_token_logits, const at::Tensor& candidate_ids,
      const at::Tensor& q_rows, const SpeculativeVerifySamplingInfo&, Sampler&,
      bool block_verification = false,
      const std::function<void(at::Tensor&)>& sync = {});
  bool uses_triton_accept_bonus() const { return use_triton_accept_bonus_; }
  DFlashPrefillCompletionOutput forward_prefill(const ForwardBatch&,
      const SamplingBatchInfo&, const DFlashPrefillInput&);
  DFlashPrefillCompletionOutput complete_prefill(ModelRunnerOutput,
      const ForwardBatch&, const DFlashPrefillCompletionInput&);
  DFlashVerifyCompletionOutput complete_verify_greedy(ModelRunnerOutput,
      const DFlashVerifyCompletionInput&);
  DFlashVerifyCompletionOutput complete_verify_selector(ModelRunnerOutput,
      const DFlashVerifyCompletionInput&, const at::Tensor& candidate_ids,
      const at::Tensor& q_rows, const SpeculativeVerifySamplingInfo&, Sampler&,
      bool block_verification = false);
  ForwardBatch prepare_target_verify(const ForwardBatch& committed,
      const at::Tensor& draft_tokens, const at::Tensor& positions,
      const at::Tensor& verify_cache_locs, std::shared_ptr<PagedAttentionPlan>,
      const std::function<void(ForwardBatch&)>& prepare_mamba_track,
      const at::Tensor& nxt_kv_lens_cpu = {},
      std::optional<std::int64_t> nxt_kv_lens_sum = std::nullopt) const;
  // Prepared eager/captured phase body; the existing graph runner owns replay.
  ModelRunnerOutput forward_target_verify(ModelRunner&, ForwardBatch&);
  // Direct recurrent-state commit after target verify. The track interval is
  // the scheduler's resolved mamba_track_grid, not the raw KV page size.
  void update_target_mamba_state_after_verify(AttentionBackend&,
      bool need_mamba_verify_commit, const at::Tensor& seq_lens_pre_verify,
      const at::Tensor& seq_lens_post_verify, const at::Tensor& commit_lens,
      const at::Tensor& mamba_track_indices, std::int64_t track_interval,
      const at::Tensor& req_pool_indices);
  DFlashDraftBlock prepare_draft_block(const at::Tensor& bonus_tokens,
      const at::Tensor& prefix_lens, const at::Tensor& req_pool_indices,
      const at::Tensor& req_to_token, std::int64_t mask_token_id);
  ForwardBatch prepare_draft_forward(ModelRunner&, const DFlashDraftForwardInput&,
      std::shared_ptr<PagedAttentionPlan>);
  // The caller registers the sampler capture tail before capture and stages
  // sampler parameters before replay. This body can be
  // captured by the existing speculative graph runner; it owns no graph.
  DFlashDraftForwardOutput forward_selector_draft(ModelRunner&, ForwardBatch&,
      const DFlashDraftBlock&, DFlashSelectorHooks&,
      const DFlashSelectorSamplingInfo*, bool sampling_enabled,
      SelectorDraftSampler* graph_sampler = nullptr);
  bool uses_triton_prepare_block() const { return use_triton_prepare_block_; }
  // Head binding happens before this call through the model-owned hook.
  DFlashSelectorOutput propose_selector_block(DFlashSelectorHooks&,
      const at::Tensor& hidden_states, std::int64_t bs, const at::Tensor& anchors,
      const DFlashSelectorSamplingInfo*, bool sampling_enabled);
  at::Tensor compute_compact_draft_seq_lens(const at::Tensor&) const;
  void compute_compact_draft_seq_lens_host(const at::Tensor&, at::Tensor out) const;
  void fill_compact_seq_lens_cpu_bound(const at::Tensor& batch_seq_lens_cpu,
      const at::Tensor& nxt_kv_lens_cpu, at::Tensor out) const;
  at::Tensor gather_req_to_token_masked(const at::Tensor& req_to_token,
      at::Tensor req_pool_indices, const at::Tensor& pos2d, at::Tensor mask,
      const std::string& context) const;
  at::Tensor gather_req_to_token_segments(const at::Tensor& req_to_token,
      at::Tensor req_pool_indices, const at::Tensor& start, at::Tensor lengths) const;
  void rebuild_compact_draft_cache(const at::Tensor& draft_req_to_token,
      const at::Tensor& target_req_to_token, const at::Tensor& req_pool_indices,
      const at::Tensor& prefix_lens, const at::Tensor& draft_prefix_lens,
      const at::Tensor& verify_out_cache_loc_2d, std::int64_t bs,
      std::int64_t block_size, const at::Tensor& full_to_swa = {});
  void init_fused_kv_helper();
  // Compiles the per-step run-time kernel specializations for every batch
  // the scheduler can form, before serving.
  void prepare_kernels();
  void append_target_hidden_to_draft_kv_by_loc(at::Tensor target_hidden,
      at::Tensor cache_loc, at::Tensor positions, at::Tensor cache_loc_2d = {},
      at::Tensor commit_lens = {}, at::Tensor swa_cache_loc = {});
  bool uses_fused_kv_materialize() const { return use_fused_kv_materialize_; }
  // Native scheduler protocol (the shared EAGLE/DSpark step engine), mapped
  // onto forward_batch_generation: extend = target FULL capture plus draft
  // context write; decode = one block round relayed through the future map.
  TpModelWorker& target_worker() const;
  void finish_startup();
  const Info& info() const noexcept override { return info_; }
  // DP attention: the target's hooks.
  bool supports_dp_attention() const noexcept override { return target_ && target_->supports_dp_attention(); }
  bool require_mlp_tp_gather() const noexcept override { return !target_ || target_->require_mlp_tp_gather(); }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override {
    return target_worker().dp_attention_device_exchange();
  }
  void set_dp_attention_cpu_exchange(MLPSyncBatchInfo::Exchange e) override {
    if (target_) target_->set_dp_attention_cpu_exchange(std::move(e));
  }
  const PrefillCudaGraphRunner* prefill_cuda_graph_runner() const noexcept override {
    return target_ ? target_->prefill_cuda_graph_runner() : nullptr;
  }
  // DFLASH on an MLP-synchronized batch. A target whose backend stages paged
  // verify plans is not admitted: its prepared plan predates the DP padding
  // rows.
  bool supports_dp_speculation() const noexcept override;
  void set_speculative_dp_step(SpeculativeDpStep) override;
  void set_device_timer(std::shared_ptr<DeviceTimer>) override;
  ModelRunner& model_runner() override { return target_worker().model_runner(); }
  HiCacheDevicePools get_hicache_device_pools() const override;
  RequestToTokenPool& request_to_token_pool() override { return target_worker().request_to_token_pool(); }
  void clear_cache_pool() override {}
  ModelRunnerOutput forward(ForwardBatch&) override;
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& l, const SamplingBatchInfo& s) override {
    return target_worker().launch_sample(l, s);
  }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override {
    return target_worker().collect_sample(p);
  }
  void begin_external_sequence(std::int64_t s, std::int64_t r, std::int64_t p) override {
    target_worker().begin_external_sequence(s, r, p);
  }
  void assign_kv_locations(std::int64_t s, std::int64_t p, std::span<const std::int32_t> x) override {
    target_worker().assign_kv_locations(s, p, x);
  }
  void assign_kv_locations_batch(std::span<const KvLocationWrite> x) override {
    target_worker().assign_kv_locations_batch(x);
  }
  void end_kv_sequence(std::int64_t s) override;
  std::int64_t kv_sequence_length(std::int64_t s) const override { return target_worker().kv_sequence_length(s); }
  std::int64_t kv_page_table_entries() const override { return target_worker().kv_page_table_entries(); }
  void copy_recurrent_slot(std::int64_t a, std::int64_t b) override { target_worker().copy_recurrent_slot(a, b); }
  void clear_recurrent_slot(std::int64_t s) override { target_worker().clear_recurrent_slot(s); }
  void sync_kv_mapping(const SwaMappingUpdate& update, std::span<const std::int64_t> mapping) override {
    target_worker().sync_kv_mapping(update, mapping);
  }
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>, const SamplingBatchInfo*) override;
  void sample_decode_step(DecodeStep& s, const SamplingBatchInfo& m) override { target_worker().sample_decode_step(s, m); }
  std::vector<SampledToken> collect_decode_step(DecodeStep& s) override { return target_worker().collect_decode_step(s); }
  std::int64_t max_decode_step_batch() const override { return target_worker().max_decode_step_batch(); }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>, std::size_t,
      std::span<const std::int64_t>, std::int64_t) override;
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>, std::size_t,
      std::span<const std::int64_t>, std::int64_t, const SamplingBatchInfo*,
      const std::function<void()>&) override;
  std::vector<SpeculativeModelOutput> peek_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override;
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override;
  std::int64_t max_speculative_step_batch() const override {
    return static_cast<std::int64_t>(info_.max_running_requests);
  }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>,
      std::int64_t) override;
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, bool) override;
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest>) override;
  void end_speculative_sequence(std::int64_t) override;
  void draft_extend_for_prefill(std::span<const std::int64_t>) override {}
  void truncate_kv_sequence(std::int64_t s, std::int64_t n) override { target_worker().truncate_kv_sequence(s, n); }
  DecodeGraphState decode_cuda_graph_state() const override { return target_worker().decode_cuda_graph_state(); }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey& k) const override {
    return target_worker().decode_cuda_graph_node_count(k);
  }
  void invalidate_decode_cuda_graphs() override;
  bool flashinfer_allreduce_enabled() const override { return target_worker().flashinfer_allreduce_enabled(); }
  std::uint64_t flashinfer_allreduce_calls() const override { return target_worker().flashinfer_allreduce_calls(); }
  void shutdown_collectives() override;
 private:
  struct StartupBundle;
  DFlashWorkerV2(const PackageKernels&, ModelRunner&, StartupBundle);
  static StartupBundle build_startup(ModelRunner&, const ServerArgs&,
      const AotKernelPackage&, DraftModelOptions, Tokenizer*, bool,
      std::function<at::Tensor(const at::Tensor&)>);
  DFlashVerifyCompletionOutput forward_decode(const ForwardBatch&,
      const DFlashDraftInputV2&, const DFlashDecodeInput&,
      const DFlashSelectorSamplingInfo*, const SpeculativeVerifySamplingInfo*,
      Sampler*, bool block_verification);
  // Attention-DP target verify on the launched round's synchronized counts: a
  // voted graph replay, else the runner's eager MLP sync
  // (prepare_mlp_sync_batch, planned forward, post_forward_mlp_sync_batch).
  ModelRunnerOutput run_verify_dp(ModelRunner&, ForwardBatch&);
  void idle_verify();
  void adjust_verify_logits(at::Tensor&, const DFlashVerifyCompletionInput&);
  DFlashVerifyCompletionOutput finish_verify(ModelRunnerOutput,
      const DFlashVerifyCompletionInput&, DFlashAcceptOutput);
  // Declared first: the owned target outlives the draft and every borrower.
  std::unique_ptr<TpModelWorker> target_;
  // Then the draft: scratch and helper tensors die before its owned runner.
  std::unique_ptr<DraftTpModelWorker> draft_worker_;
  ModelRunner* target_model_runner_ = nullptr;
  std::unique_ptr<SpecTpSync> tp_sync_;
  std::unique_ptr<SelectorDraftSampler> draft_sampler_;
  bool use_quant_head_ = false;
  bool need_mamba_verify_commit_ = false;
  std::int64_t mask_token_id_ = 0;
  void ensure_draft_block_buffers(std::int64_t bs);
  void ensure_accept_bonus_buffers(std::int64_t bs, std::int64_t block_size);
  DFlashAcceptOutput next_accept_bonus_buffers(std::int64_t bs, std::int64_t block_size);
  void append_target_hidden_sequential(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&);
  void append_target_hidden_fused(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&);
  void write_layer_kv(std::size_t, at::Tensor, at::Tensor, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&);
  const PackageKernels& kernels_;
  DFlashModelHooks& draft_model_;
  KVLayerRouter* router_ = nullptr;
  at::Device device_;
  std::int64_t max_position_hint_;
  std::optional<std::int64_t> draft_window_size_;
  std::int64_t draft_compact_page_size_;
  std::int64_t block_size_;
  bool use_fused_kv_materialize_ = true, logged_padding_trim_ = false;
  std::unique_ptr<FusedKVMaterializeHelper> fused_kv_helper_;
  std::int64_t accept_bonus_buffer_cap_ = 0;
  std::size_t accept_bonus_buffer_slot_ = 0;
  bool use_triton_accept_bonus_ = true;
  at::Tensor accept_len_buf_;
  std::array<at::Tensor, 2> commit_lens_bufs_, bonus_id_bufs_, out_tokens_bufs_, new_seq_lens_bufs_;
  DFlashDraftBlock draft_block_buffers_;
  at::Tensor block_pos_offsets_;
  at::Tensor draft_probs_buf_;
  bool use_triton_prepare_block_ = true;
  bool block_verification_ = false;
  // Serving relay (FutureMap): per-request committed length and bonus token on
  // the device; host sessions follow the scheduler's launch/collect order.
  struct Session { bool active = false; std::int64_t host_base = 0, in_flight = 0; };
  Info info_;
  std::unique_ptr<SpeculativeFutureMap> future_;
  std::vector<Session> sessions_;
  std::array<std::vector<std::int64_t>, 2> pending_slots_;
  bool needs_cpu_seq_lens_ = true;
  // A step whose rows all hold a full draft window plans from placed bounds.
  bool target_accepts_bounds_ = false, draft_needs_cpu_seq_lens_ = true;
  std::optional<std::int64_t> draft_read_window_;
  // Under attention DP the noise embedding is a local lookup in the full table,
  // gathered once at startup.
  at::Tensor full_embed_;
  std::optional<SpeculativeDpStep> dp_step_;
  // The synchronized counts of the round being launched (null outside DP).
  const SpeculativeDpStep* round_dp_ = nullptr;
};
}  // namespace qvac_grid
