// GlmMoeDsaForCausalLM NEXTN hooks of the shared EagleWorker: draft, verify
// and draft-extend CUDA graphs (eager above the largest bucket), with or
// without attention DP.

#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_eagle_backend.h"

#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/model_executor/speculative_cuda_graph_runner.h"
#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_draft_model.h"
#include "qvac_grid/speculative/eagle_utils.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace qvac_grid {

// EAGLEDraft{,Extend}CudaGraphRunner fixed inputs and DSA metadata (the
// NativeSparseAttnMultiStepBackend's capture/replay of DECODE steps and the
// draft extend's DRAFT_EXTEND_V2 window).
class GlmMoeDsaDraftInputs final : public SpeculativeGraphInput {
 public:
  GlmMoeDsaDraftInputs(ModelRunner& runner, const PackageKernels& kernels, std::int64_t hidden_size,
                       std::int64_t index_width, std::int64_t batch, std::int64_t width, bool extend)
      : runner_(runner), kernels_(kernels), index_width_(index_width), batch_(batch),
        width_(width), extend_(extend) {
    const auto opts = at::TensorOptions().device(runner.device());
    ids_ = at::zeros({extend ? batch * width : batch}, opts.dtype(at::kLong));
    slots_ = at::zeros({batch}, opts.dtype(at::kInt));
    positions_ = at::zeros({extend ? batch * width : (width - 2) * batch}, opts.dtype(at::kLong));
    hidden_ = at::zeros({ids_.numel(), hidden_size}, opts.dtype(at::kBFloat16));
    selected_ = at::arange(batch, opts.dtype(at::kLong)) * width + width - 1;
    // index_share_for_mtp_iteration: the chain reuses the seed's top-k rows.
    if (!extend) carry_.push_back(at::full({batch, index_width}, -1, opts.dtype(at::kInt)));
    const auto count = extend ? 1 : width - 2;
    for (std::int64_t i = 0; i < count; ++i) {
      auto pos = extend ? positions_ : positions_.narrow(0, i * batch, batch);
      batches_.push_back(runner.draft_graph_batch(
          extend ? ForwardMode::DRAFT_EXTEND_V2 : ForwardMode::DECODE, pos, slots_,
          extend ? selected_ : at::Tensor()));
      // Attention DP: every shard replays this bucket (MAX_LEN rows); the
      // head projects one row per request.
      if (const auto& dp = runner.dp_attention_config())
        batches_.back().init_dp_graph_counts(*dp, extend ? width : 1, 1);
      fill_padding(batches_.back());
    }
  }
  void prepare_capture() override {
    // Resolve the out-of-graph recipes (chain write locations, draft-extend
    // batch) before capture, as the attention metadata below.
    if (!extend_) {
      (void)runner_.draft_chain_batches(kernels_, positions_.narrow(0, 0, batch_), slots_, width_ - 1);
    } else {
      auto verify = batches_.front();
      verify.forward_mode = ForwardMode::TARGET_VERIFY;
      (void)eagle_draft_extend_batch(kernels_, verify);
    }
    for (std::size_t i = 0; i < batches_.size(); ++i)
      backend(i).init_forward_metadata_out_graph(batches_[i], true);
  }
  at::Tensor forward() override {
    if (!extend_) return runner_.draft_chain(ids_, positions_, hidden_, slots_, carry_, width_ - 1, batches_);
    output_ = runner_.draft_extend(ids_, positions_, hidden_, slots_, selected_, batches_.front());
    state_ = runner_.draft_step_state_rows();
    return output_.logits;
  }
  void after_warmup() override {
    for (std::size_t i = 0; i < batches_.size(); ++i) backend(i).on_after_cuda_graph_warmup();
  }
  // An attention-DP idle shard replays its peers' bucket over padding rows.
  void replay_idle(SpeculativeCudaGraphRunner& graphs) {
    const auto phase = extend_ ? SpeculativeCudaGraphRunner::Phase::Extend
                               : SpeculativeCudaGraphRunner::Phase::Draft;
    graphs.activate(phase, batch_);
    ids_.zero_(); slots_.zero_(); positions_.zero_(); hidden_.zero_();
    if (extend_) selected_.copy_(at::arange(batch_, selected_.options()) * width_ + width_ - 1);
    else carry_.front().fill_(-1);
    for (std::size_t i = 0; i < batches_.size(); ++i) {
      auto& b = batches_[i];
      b.req_pool_indices.zero_();
      fill_padding(b);
      backend(i).init_forward_metadata_out_graph(b);
    }
    graphs.replay(phase, batch_);
  }
  // True when the seed carries the index-share top-k this graph reuses.
  bool accepts(const SpeculativeStepState& state, std::int64_t n) const {
    return state.size() == 1 && state.front().sizes() == at::IntArrayRef({n, index_width_}) &&
           state.front().scalar_type() == at::kInt && state.front().device() == runner_.device();
  }
  at::Tensor draft(const at::Tensor& seeds, const at::Tensor& bases, const at::Tensor& hidden,
                   const at::Tensor& slots, const SpeculativeStepState& state,
                   SpeculativeCudaGraphRunner& graphs) {
    const auto n = slots.numel();
    if (extend_ || n <= 0 || n > batch_ || !accepts(state, n))
      throw std::invalid_argument("GlmMoeDsa draft graph needs aligned per-request index-share seeds");
    graphs.activate(SpeculativeCudaGraphRunner::Phase::Draft, batch_);
    GraphInputCopyBatch copies(&kernels_);
    copies.add_rows(ids_, seeds);
    copies.add_rows(slots_, slots);
    stage_graph_rows(hidden_, hidden);
    // The large top-k seed copies on its own (keeps the small-field group's
    // single-copy path).
    stage_graph_rows(carry_.front(), state.front(), -1);
    auto live = runner_.draft_chain_batches(kernels_, bases, slots, width_ - 1);
    for (std::size_t i = 0; i < batches_.size(); ++i) {
      copies.add_rows(positions_.narrow(0, static_cast<std::int64_t>(i) * batch_, batch_), live[i].positions);
      stage_batch(copies, batches_[i], live[i]);
    }
    copies.copy();
    for (std::size_t i = 0; i < batches_.size(); ++i)
      backend(i).init_forward_metadata_out_graph(batches_[i]);
    graphs.replay(SpeculativeCudaGraphRunner::Phase::Draft, batch_);
    return graphs.output(SpeculativeCudaGraphRunner::Phase::Draft, batch_).narrow(0, 0, n * (width_ - 1));
  }
  EagleForwardOutput extend(const at::Tensor& ids, const at::Tensor& positions, const at::Tensor& hidden,
                            const at::Tensor& slots, const at::Tensor& selected, const ForwardBatch& live,
                            SpeculativeCudaGraphRunner& graphs) {
    const auto n = slots.numel();
    if (!extend_ || n <= 0 || n > batch_)
      throw std::invalid_argument("GlmMoeDsa draft extend graph batch exceeds its capture");
    graphs.activate(SpeculativeCudaGraphRunner::Phase::Extend, batch_);
    GraphInputCopyBatch copies(&kernels_);
    copies.add_rows(ids_, ids);
    copies.add_rows(positions_, positions);
    copies.add_rows(slots_, slots);
    stage_graph_rows(hidden_, hidden);
    if (n < batch_)
      selected_.narrow(0, n, batch_ - n).copy_(at::arange(n, batch_, selected_.options()) * width_ + width_ - 1);
    // Padded selections keep their per-request last row, as at capture.
    copies.add_rows(selected_.narrow(0, 0, n), selected);
    stage_batch(copies, batches_.front(), live);
    copies.copy();
    backend(0).init_forward_metadata_out_graph(batches_.front());
    graphs.replay(SpeculativeCudaGraphRunner::Phase::Extend, batch_);
    // The next draft replay may reuse this graph pool: clone the selected
    // hidden rows; EagleWorker gathers the top-k rows it keeps.
    SpeculativeStepState rows;
    if (!state_.empty()) rows.push_back(state_.front().narrow(0, 0, n * width_));
    return {output_.logits.narrow(0, 0, n), output_.hidden_states.narrow(0, 0, n).clone(), std::move(rows)};
  }

 private:
  AttentionBackend& backend(std::size_t i) {
    return extend_ ? runner_.draft_extend_attention_backend() : runner_.draft_attention_backend(i, width_ - 1);
  }
  std::int64_t fill() const { return extend_ ? width_ + 1 : 1; }
  void fill_padding(ForwardBatch& b) {
    // resolve_draft_extend_seq_len_fill_value: synthetic history beyond the
    // fixed-width subtraction. Request row zero never persists.
    b.seq_lens.fill_(fill());
    b.out_cache_loc.zero_();
    if (extend_) dynamic_cast<DsaSpecInput&>(*b.spec_info).num_accept_tokens.fill_(width_);
  }
  void stage_batch(GraphInputCopyBatch& copies, ForwardBatch& stable, const ForwardBatch& live) {
    copies.add_rows(stable.seq_lens, live.seq_lens, fill());
    copies.add_rows(stable.out_cache_loc, live.out_cache_loc);
    copies.add_rows(stable.req_pool_indices, live.req_pool_indices);
    if (extend_)
      copies.add_rows(dynamic_cast<DsaSpecInput&>(*stable.spec_info).num_accept_tokens,
                      dynamic_cast<const DsaSpecInput&>(*live.spec_info).num_accept_tokens, width_);
  }
  ModelRunner& runner_;
  const PackageKernels& kernels_;
  std::int64_t index_width_, batch_, width_;
  bool extend_;
  at::Tensor ids_, slots_, positions_, hidden_, selected_;
  SpeculativeStepState carry_, state_;
  std::vector<ForwardBatch> batches_;
  SpeculativeDraftOutput output_;
};

GlmMoeDsaEagleDraftWorker::GlmMoeDsaEagleDraftWorker(ModelRunner& runner, GlmMoeDsaPools pools,
    std::unique_ptr<DraftTpModelWorker> draft, std::shared_ptr<PackageKernels> kernels,
    std::int64_t width, std::int64_t max_batch, bool target_graphs)
    : runner_(runner), target_(dynamic_cast<GlmMoeDsaExecutableModel&>(runner.model())),
      pools_(std::move(pools)), kernels_(std::move(kernels)), width_(width), max_batch_(max_batch),
      graph_request_capacity_(aligned_cuda_graph_request_capacity(max_batch,
          runner.dp_attention_enabled() ? runner.dp_attention_config()->topology.attn_tp_size() : 1)),
      index_width_(0), target_graphs_(target_graphs), ops_(*kernels_) {
  if (!draft || !pools_.requests || !pools_.dsa || width < 2 || max_batch <= 0 ||
      max_batch > pools_.requests->size() || runner.state_slots() != pools_.requests->size() + 1 ||
      !runner.attention_backend())
    throw std::invalid_argument("GlmMoeDsa EAGLE needs the target's pools, backend and a fixed chain width");
  index_width_ = target_.config().index_topk;
  set_draft_worker(std::move(draft));
  // Overlapped verification carries live lengths on the device: eager
  // verification uses DSA's static-width (full-context) metadata, sized for
  // max_batch * width query rows, so it never reads stale host lengths.
  // Verify graph capture reserves the same state itself.
  if (!target_graphs_)
    runner_.attention_backend()->init_cuda_graph_state(graph_request_capacity_,
                                                       graph_request_capacity_ * width_);
  // Resolve the target-only sampling modules before the first round.
  (void)kernels_->tvm_function("speculative_sampling_" +
      std::to_string(std::gcd(std::int64_t{4}, runner.model().vocab_size())) + "_True", "sample");
  (void)kernels_->tvm_function("sampling", "top_k_renorm_probs");
}

GlmMoeDsaEagleDraftWorker::~GlmMoeDsaEagleDraftWorker() { release_graphs(); }

std::optional<EagleStepConfig> GlmMoeDsaEagleDraftWorker::step_config() {
  return EagleStepConfig{this, &ops_, runner_.device(), runner_.devices(), runner_.state_slots(),
                         width_, &runner_.sampler(), kernels_.get()};
}

void GlmMoeDsaEagleDraftWorker::capture_draft_graphs(const std::vector<std::int64_t>& buckets) {
  auto& shared = graphs(runner_.device().index());
  using Phase = SpeculativeCudaGraphRunner::Phase;
  if (runner_.has_active_sequences() || !shared.empty(Phase::Draft) || !shared.empty(Phase::Extend) ||
      buckets.empty() || buckets.front() <= 0 || buckets.back() > graph_request_capacity_ ||
      !std::is_sorted(buckets.begin(), buckets.end()) ||
      std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end())
    throw std::invalid_argument("GlmMoeDsa draft capture needs unique sorted buckets before admission");
  const auto hidden = target_.config().hidden_size;
  // A one-step chain has no draft forward to capture. The chain graph reads
  // the seed's index-share top-k: without index_share_for_mtp_iteration no
  // seed carries one and the chain runs eagerly (on every attention-DP shard).
  std::vector<Phase> phases;
  if (width_ >= 3 && target_.config().index_share_for_mtp_iteration) phases.push_back(Phase::Draft);
  phases.push_back(Phase::Extend);
  for (auto phase : phases)
    for (auto i = buckets.rbegin(); i != buckets.rend(); ++i)
      shared.capture(phase, *i, runner_.devices(), runner_.group(),
          std::make_unique<GlmMoeDsaDraftInputs>(draft_runner(), *kernels_, hidden, index_width_, *i,
                                                 width_, phase == Phase::Extend),
          runner_.attention_tp_group());
}

void GlmMoeDsaEagleDraftWorker::begin_sequence(std::int64_t row, std::int64_t prefix) {
  draft_runner().begin_external_sequence(row, 0, prefix);
}

void GlmMoeDsaEagleDraftWorker::assign_locations(std::int64_t row, std::int64_t start,
                                                 std::span<const std::int32_t> locations) {
  draft_runner().assign_kv_locations(row, start, locations);
}

void GlmMoeDsaEagleDraftWorker::end_sequence(std::int64_t row) {
  if (draft_runner().draft_sequence_length(row) >= 0) draft_runner().end_kv_sequence(row);
}

std::vector<EagleSeed> GlmMoeDsaEagleDraftWorker::extend_prefill(
    std::span<const SpeculativePrefillRequest> requests) {
  if (requests.empty()) {
    // An idle attention-DP shard's draft extend joins its peers' prefill.
    if (dp_step_)
      draft_runner().draft_forward_idle(ForwardMode::EXTEND, 1, draft_runner().draft_extend_attention_backend());
    return {};
  }
  std::vector<EagleSeed> seeds;
  std::vector<std::int64_t> slots, starts;
  std::vector<std::int32_t> lengths;
  std::vector<at::Tensor> ids, positions, hidden;
  std::unordered_set<std::int64_t> seen;
  std::int64_t total = 0;
  // Validate every row before mutating the draft or seeding a session.
  for (const auto& r : requests) {
    if (r.state_slot <= 0 || r.state_slot >= runner_.state_slots() ||
        !seen.insert(r.state_slot).second || r.start < 0 || r.token_ids.dim() != 1 ||
        r.token_ids.numel() <= 0 || r.positions.sizes() != r.token_ids.sizes() ||
        r.hidden_states.dim() != 2 || r.hidden_states.size(0) != r.token_ids.numel() ||
        r.token_ids.scalar_type() != at::kLong || r.positions.scalar_type() != at::kLong ||
        r.hidden_states.scalar_type() != at::kBFloat16 ||
        r.token_ids.device() != runner_.device() || r.positions.device() != runner_.device() ||
        r.hidden_states.device() != runner_.device() || r.input_embeds.defined() ||
        r.tail_token.sizes() != at::IntArrayRef({1}) || r.tail_token.scalar_type() != at::kLong ||
        r.tail_token.device() != runner_.device() ||
        r.token_ids.numel() > std::numeric_limits<std::int32_t>::max() - total)
      throw std::invalid_argument("GlmMoeDsa speculative prefill needs unique, aligned device token slices");
    if (draft_runner().draft_sequence_length(r.state_slot) != r.start ||
        !draft_runner().reserve_draft_sequence(r.state_slot, r.start + r.token_ids.numel()))
      throw std::logic_error("GlmMoeDsa speculative prefill is inactive, discontinuous or unplaced");
    total += r.token_ids.numel();
    slots.push_back(r.state_slot);
    starts.push_back(r.start);
    lengths.push_back(static_cast<std::int32_t>(r.token_ids.numel()));
  }
  for (const auto& r : requests) {
    const auto n = r.token_ids.numel();
    // forward_draft_extend: each request's ids shift left by one and take the
    // sampled (or next prompt) token as their tail.
    ids.push_back(n == 1 ? r.tail_token : at::cat({r.token_ids.narrow(0, 1, n - 1), r.tail_token}));
    positions.push_back(r.positions);
    hidden.push_back(r.hidden_states);
  }
  auto output = draft_runner().draft_prefill(at::cat(ids), pack_speculative_prefill_rows(positions),
      pack_speculative_prefill_rows(hidden), slots, starts, lengths, at::Tensor{});
  const auto state = draft_runner().draft_step_state();
  for (std::size_t i = 0; i < requests.size(); ++i) {
    if (!requests[i].seed) continue;
    SpeculativeStepState selected;
    for (const auto& t : state) selected.push_back(t.narrow(0, static_cast<std::int64_t>(i), 1));
    const auto row = static_cast<std::int64_t>(i);
    seeds.push_back({slots[i], starts[i] + lengths[i], requests[i].tail_token,
                     {output.logits.narrow(0, row, 1), output.hidden_states.narrow(0, row, 1)},
                     std::move(selected)});
  }
  return seeds;
}

void GlmMoeDsaEagleDraftWorker::eagle_set_dp_step(const SpeculativeDpStep* step) {
  dp_step_ = step;
  draft_runner().set_draft_dp_step(step);
}

std::optional<std::int64_t> GlmMoeDsaEagleDraftWorker::replay_bucket(
    const SpeculativeCudaGraphRunner& graphs, SpeculativeCudaGraphRunner::Phase phase,
    std::int64_t local) const {
  if (graphs.empty(phase)) return std::nullopt;
  const auto requests = dp_step_
      ? *std::max_element(dp_step_->num_tokens.begin(), dp_step_->num_tokens.end()) : local;
  return graphs.replay_bucket(phase, requests);
}

void GlmMoeDsaEagleDraftWorker::eagle_idle(std::size_t drafts) {
  if (!dp_step_ || drafts + 1 != static_cast<std::size_t>(width_))
    throw std::logic_error("GlmMoeDsa idle NEXTN round needs a synchronized fixed-width DP step");
  using Phase = SpeculativeCudaGraphRunner::Phase;
  auto& shared = graphs(runner_.device().index());
  // The same graph/eager choice as the live shards (global votes, the
  // largest shard's bucket).
  const auto idle_graph = [&](Phase phase, bool vote) {
    const auto bucket = replay_bucket(shared, phase, 0);
    if (!vote || !bucket) return false;
    dynamic_cast<GlmMoeDsaDraftInputs&>(shared.input(phase, *bucket)).replay_idle(shared);
    return true;
  };
  if (!idle_graph(Phase::Draft, dp_step_->can_run_draft_cuda_graph && dp_step_->can_run_decode_cuda_graph))
    for (std::size_t i = 0; i + 1 < drafts; ++i)
      draft_runner().draft_forward_idle(ForwardMode::DECODE, 1, draft_runner().draft_attention_backend(i, drafts));
  const auto empty = at::empty({0}, at::TensorOptions().device(runner_.device()).dtype(at::kLong));
  active_rows_.clear();
  (void)eagle_verify(empty, empty, empty, {});
  if (!idle_graph(Phase::Extend, dp_step_->can_run_decode_cuda_graph))
    draft_runner().draft_forward_idle(ForwardMode::DRAFT_EXTEND_V2, width_,
                                      draft_runner().draft_extend_attention_backend());
}

void GlmMoeDsaEagleDraftWorker::prepare_step(std::span<const std::int64_t> rows) {
  active_rows_.assign(rows.begin(), rows.end());
}

bool GlmMoeDsaEagleDraftWorker::eagle_sequence_ready(std::int64_t row) const {
  return runner_.kv_sequence_active(row) && draft_runner().draft_sequence_length(row) >= 0;
}

bool GlmMoeDsaEagleDraftWorker::eagle_reserve(std::int64_t row, std::int64_t length) {
  return length <= static_cast<std::int64_t>(runner_.request_token_locations(row).size()) &&
         draft_runner().reserve_draft_sequence(row, length);
}

at::Tensor GlmMoeDsaEagleDraftWorker::eagle_draft(const at::Tensor& seeds, const at::Tensor& bases,
    const at::Tensor& hidden, const at::Tensor& slots, const SpeculativeStepState& state,
    std::size_t drafts, std::span<const std::int64_t>) {
  using Phase = SpeculativeCudaGraphRunner::Phase;
  auto& shared = graphs(runner_.device().index());
  const bool vote = !dp_step_ || (dp_step_->can_run_draft_cuda_graph && dp_step_->can_run_decode_cuda_graph);
  if (drafts + 1 == static_cast<std::size_t>(width_) && vote)
    if (auto bucket = replay_bucket(shared, Phase::Draft, slots.numel())) {
      auto& input = dynamic_cast<GlmMoeDsaDraftInputs&>(shared.input(Phase::Draft, *bucket));
      // A seed without the index-share top-k drafts eagerly; under attention
      // DP the round's vote already covered every shard's seeds.
      if (input.accepts(state, slots.numel()))
        return input.draft(seeds, bases, hidden, slots, state, shared);
      if (dp_step_)
        throw std::logic_error("GlmMoeDsa DP draft vote admitted a seed without its index-share top-k");
    }
  // NativeSparseAttnMultiStepBackend: one DSA backend per DECODE step, all
  // over the committed prefix; positions and write locations advance. Under
  // attention DP each step plans its padded batch in the draft forward.
  std::vector<at::Tensor> positions;
  auto batches = draft_runner().draft_chain_batches(*kernels_, bases, slots, drafts);
  for (std::size_t i = 0; i + 1 < drafts; ++i) {
    positions.push_back(batches[i].positions);
    if (!dp_step_)
      draft_runner().draft_attention_backend(i, drafts).init_forward_metadata_out_graph(batches[i]);
  }
  auto packed = positions.empty() ? at::empty({0}, bases.options()) : at::cat(positions);
  return draft_runner().draft_chain(seeds, packed, hidden, slots, state, drafts, batches);
}

EagleForwardOutput GlmMoeDsaEagleDraftWorker::eagle_verify(const at::Tensor& candidates,
    const at::Tensor& positions, const at::Tensor& slots, const at::Tensor&) {
  ForwardBatch b;
  b.device = runner_.device();
  b.forward_mode = ForwardMode::TARGET_VERIFY;
  b.batch_size = slots.numel();
  b.input_ids = candidates;
  b.positions = positions;
  b.req_pool_indices = slots.to(at::kLong);
  // Committed prefix (excluding the verified window), as the DSA verify
  // metadata expands it by 1..width per request.
  b.seq_lens = positions.view({b.batch_size, width_}).select(1, 0).to(at::kInt);
  b.req_pool_indices_cpu = active_rows_;
  b.seq_lens_cpu.assign(b.batch_size, 0);
  b.capture_hidden_mode = CaptureHiddenMode::FULL;
  // Device-committed lengths: full-context DSA tables in eager verification.
  b.can_run_decode_cuda_graph = true;
  auto rows = at::repeat_interleave(b.req_pool_indices, width_, 0);
  b.out_cache_loc = pools_.requests->req_to_token().index({rows, positions}).to(at::kLong);
  auto spec = std::make_shared<DsaSpecInput>();
  spec->draft_token_num = width_;
  b.spec_info = std::move(spec);
  ForwardContextScope scope({*runner_.attention_backend()});
  // Attention DP: the round's counts and its global decode-graph vote.
  if (dp_step_) b.init_speculative_mlp_sync_fields(dp_step_->num_tokens,
      dp_step_->num_tokens_for_logprob, dp_step_->can_run_decode_cuda_graph);
  std::optional<LogitsProcessorOutput> replayed;
  if (target_graphs_ && b.can_run_decode_cuda_graph) replayed = replay_glm_moe_dsa_verify(runner_, b);
  LogitsProcessorOutput output;
  if (replayed) {
    output = std::move(*replayed);
  } else if (dp_step_) {
    // Eager verify on the MLP-synchronized rows (an idle shard: IDLE over
    // padding rows), restored afterwards.
    if (!b.batch_size) b.forward_mode = ForwardMode::IDLE;
    b.prepare_mlp_sync_batch(*runner_.dp_attention_config(),
        runner_.attention_backend()->get_cuda_graph_seq_len_fill_value(), kernels_.get());
    if (is_idle(b.forward_mode)) {
      output = target_.forward(b).logits_output;
    } else {
      // Device-committed lengths: full-context DSA tables.
      b.can_run_decode_cuda_graph = true;
      output = target_.forward_target_verify(b);
    }
    b.post_forward_mlp_sync_batch(output);
  } else {
    output = target_.forward_target_verify(b);
  }
  verify_batch_ = std::move(b);
  return {output.next_token_logits, output.hidden_states, {}};
}

void GlmMoeDsaEagleDraftWorker::eagle_commit_device(const SpeculativeStep&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor& accept_lens,
    const at::Tensor&, const at::Tensor&) {
  // No recurrent state: the DSA pools keep every verified row and the next
  // round's metadata reads only the committed prefix.
  extend_accept_lens_ = accept_lens.to(at::kInt);
}

EagleForwardOutput GlmMoeDsaEagleDraftWorker::eagle_extend(const at::Tensor& predicts,
    const at::Tensor& positions, const at::Tensor& hidden, const at::Tensor& slots,
    const at::Tensor& selected) {
  auto b = eagle_draft_extend_batch(*kernels_, verify_batch_);
  auto spec = std::make_shared<DsaDraftInput>();
  spec->draft_token_num = width_;
  spec->num_accept_tokens = extend_accept_lens_;
  b.spec_info = std::move(spec);
  using Phase = SpeculativeCudaGraphRunner::Phase;
  auto& shared = graphs(runner_.device().index());
  if (!dp_step_ || dp_step_->can_run_decode_cuda_graph)
    if (auto bucket = replay_bucket(shared, Phase::Extend, slots.numel())) {
      auto& input = dynamic_cast<GlmMoeDsaDraftInputs&>(shared.input(Phase::Extend, *bucket));
      return input.extend(predicts, positions, hidden, slots, selected, b, shared);
    }
  // Under attention DP the draft forward plans the padded batch.
  if (!dp_step_) draft_runner().draft_extend_attention_backend().init_forward_metadata_out_graph(b);
  auto out = draft_runner().draft_extend(predicts, positions, hidden, slots, selected, b);
  return {out.logits, out.hidden_states, draft_runner().draft_step_state_rows()};
}

void GlmMoeDsaEagleDraftWorker::eagle_commit_host(const SpeculativeStep& step, std::size_t i,
    std::int64_t, std::int64_t, std::int64_t keep, std::span<const std::int64_t>) {
  // The scheduler keeps the reserved lookahead; only the draft's committed
  // length follows the accepted run.
  draft_runner().truncate_draft_sequence(step.state_slots[i], keep);
}

void GlmMoeDsaEagleDraftWorker::eagle_abort(std::int64_t row) noexcept {
  try { draft_runner().end_kv_sequence(row); } catch (...) {}
}

void GlmMoeDsaEagleDraftWorker::eagle_sync_acceptance(at::Tensor& predicts, at::Tensor& indices,
                                                      at::Tensor& counts) {
  // Each attention-DP shard accepts its own rows: broadcast within its
  // attention-TP group (the TP group without attention DP).
  if (auto group = runner_.attention_tp_group(); group && group->process_rank_mode() &&
      group->world_size() > 1) {
    group->broadcast(predicts, 0);
    group->broadcast(indices, 0);
    group->broadcast(counts, 0);
  }
}

void GlmMoeDsaEagleDraftWorker::eagle_broadcast(at::Tensor& values) {
  if (auto group = runner_.group(); group && group->process_rank_mode()) group->broadcast(values, 0);
}

}  // namespace qvac_grid
