#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/kernels/grammar_ops.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/sampling/sampler.h"
#include "qvac_grid/kernels/batch_invariant_ops.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include "qvac_grid/speculative/grammar_tree.h"
#include <iostream>
#include <numeric>
#include <limits>
#include <algorithm>
#include <c10/cuda/CUDAStream.h>
#include <iterator>
#include <stdexcept>
#include <utility>
#include <unordered_set>

namespace qvac_grid {
EagleWorker::EagleWorker(std::unique_ptr<TpModelWorker> target,
    std::unique_ptr<EagleDraftWorker> draft)
    : EagleWorker([&]() -> EagleStepConfig {
        if (!target || !draft) throw std::invalid_argument("EAGLE requires a target and a draft worker");
        return draft->step_config().value_or(EagleStepConfig{nullptr,nullptr,at::Device(at::kCPU),{},0,0,nullptr,nullptr});
      }()) {
  target_ = std::move(target); draft_ = std::move(draft);
  if (backend_) {
    step_info_ = target_->info();
    auto& spec = step_info_->speculative;
    spec.kind = Info::Speculative::Kind::kStep;
    if (spec.num_steps == 0) spec.num_steps = verify_width_ - 1;
    if (spec.eagle_topk == 0) spec.eagle_topk = 1;
    spec.num_draft_tokens = active_width_;
    spec.alloc_len_per_decode = std::max(spec.alloc_len_per_decode, verify_width_);
  }
  if (!target_ || !draft_)
    throw std::invalid_argument("EAGLE requires a target and a draft worker");
}
EagleWorker::~EagleWorker() { if (draft_) draft_->release_graphs(); }
void EagleWorker::shutdown_collectives() {
  if (draft_) draft_->release_graphs();
  draft_.reset();
  backend_ = nullptr;
  target_->shutdown_collectives();
}

void EagleWorker::begin_external_sequence(std::int64_t slot, std::int64_t recurrent, std::int64_t prefix) {
  target_->begin_external_sequence(slot,recurrent,prefix);
  if (backend_) draft_->begin_sequence(slot,prefix);
}
void EagleWorker::assign_kv_locations(std::int64_t slot, std::int64_t start, std::span<const std::int32_t> loc) {
  target_->assign_kv_locations(slot,start,loc);
  if (backend_) draft_->assign_locations(slot,start,loc);
}
void EagleWorker::assign_kv_locations_batch(std::span<const KvLocationWrite> writes) {
  target_->assign_kv_locations_batch(writes);
  if (backend_) for (const auto& w : writes) draft_->assign_locations(w.state_slot,w.start,w.locations);
}
void EagleWorker::end_speculative_sequence(std::int64_t slot) {
  if (backend_) {
    if (in_flight(slot)) throw std::logic_error("cannot end an in-flight speculative request");
    clear(slot);
  }
  draft_->end_sequence(slot);
}
namespace {
// The backend reads the synchronized counts only for the phases of one call.
struct DpStepScope {
  EagleWorkerBackend* backend;
  DpStepScope(EagleWorkerBackend* b, const std::optional<SpeculativeDpStep>& step) : backend(step ? b : nullptr) {
    if (backend) backend->eagle_set_dp_step(&*step);
  }
  ~DpStepScope() { if (backend) backend->eagle_set_dp_step(nullptr); }
};
}  // namespace
void EagleWorker::set_speculative_dp_step(SpeculativeDpStep step) {
  if (!supports_dp_speculation() || dp_step_ || step.num_tokens.empty() ||
      step.num_tokens.size() != step.num_tokens_for_logprob.size())
    throw std::logic_error("DP speculative step requires a DP backend and one count per shard");
  dp_step_ = std::move(step);
}
bool EagleWorker::speculative_draft_cuda_graph_vote(std::span<const std::int64_t> slots) const {
  // A draft without its carried DSA top-k seed runs eagerly (merging drops the
  // carry).
  return std::all_of(slots.begin(), slots.end(), [this](std::int64_t slot) {
    return !sessions_.at(slot).seed_step_state.empty();
  });
}
std::optional<SpeculativeStep> EagleWorker::launch_speculative_step(
    std::span<const std::int64_t> slots, std::size_t n, std::span<const std::int64_t> tracks,
    std::int64_t interval, const SamplingBatchInfo* sampling, const std::function<void()>& barrier) {
  if (!backend_) return target_->launch_speculative_step(slots,n,tracks,interval,sampling,barrier);
  if (std::unordered_set<std::int64_t>(slots.begin(),slots.end()).size()!=slots.size())
    throw std::invalid_argument("speculative request rows must be unique");
  const auto dp_step = std::exchange(dp_step_, std::nullopt);
  const DpStepScope scope(backend_, dp_step);
  if (dp_step && slots.empty()) {
    // An IDLE batch: draft, verify and draft extend run their collectives over
    // zero local rows; nothing is committed.
    if (adaptive_) throw std::logic_error("adaptive speculation is off under attention DP");
    backend_->eagle_idle(n);
    return std::nullopt;
  }
  draft_->prepare_step(slots);
  auto step = launch(slots,n,tracks,interval,sampling,barrier);
  // Peers already launched this step's collectives: no row may drop out.
  if (dp_step && !step)
    throw std::logic_error("a DP-attention speculative step could not reserve its KV");
  return step;
}
std::vector<SpeculativeModelOutput> EagleWorker::speculative_decode_greedy_batch(
    std::span<const SpeculativeDecodeRequest> requests, std::size_t n,
    std::span<const std::int64_t> tracks, std::int64_t interval) {
  if (!backend_) return target_->speculative_decode_greedy_batch(requests,n,tracks,interval);
  if (!tracks.empty() && tracks.size()!=requests.size()) throw std::invalid_argument("speculative track rows differ");
  std::vector<SpeculativeModelOutput> output;
  const auto group=static_cast<std::size_t>(max_batch());
  for (std::size_t begin=0;begin<requests.size();begin+=group) {
    const auto part=requests.subspan(begin,std::min(group,requests.size()-begin));
    std::vector<std::int64_t> rows;
    for (const auto& r:part) rows.push_back(r.state_slot);
    auto step=launch_speculative_step(rows,n,tracks.empty()?tracks:tracks.subspan(begin,part.size()),interval,nullptr,{});
    if (!step) { for(std::size_t i=0;i<part.size();++i) output.push_back({{},0,false,false,true});continue; }
    auto collected=collect(*step,part);
    output.insert(output.end(),std::make_move_iterator(collected.begin()),std::make_move_iterator(collected.end()));
  }
  return output;
}
void EagleWorker::extend_speculative_sequence(std::int64_t slot, std::int64_t start,
    const at::Tensor& ids, const at::Tensor& pos, const at::Tensor& hidden, const at::Tensor& tail, bool seed) {
  if (!backend_) return target_->extend_speculative_sequence(slot,start,ids,pos,hidden,tail,seed);
  const SpeculativePrefillRequest request{slot,start,ids,pos,hidden,tail,seed};
  extend_speculative_batch({&request,1});
}
void EagleWorker::extend_speculative_batch(std::span<const SpeculativePrefillRequest> requests) {
  if (!backend_) return target_->extend_speculative_batch(requests);
  for (const auto& r:requests) if (active(r.state_slot))
    throw std::logic_error("speculative prefill session is already active");
  // DP attention: the prefill's draft extend runs on the synchronized round; an
  // empty request list is an idle shard's draft extend.
  const auto dp_step = std::exchange(dp_step_, std::nullopt);
  const DpStepScope scope(backend_, dp_step);
  for (auto& s:draft_->extend_prefill(requests)) seed(s.slot,s.length,s.tail,s.output,std::move(s.state));
}

EagleWorker::EagleWorker(EagleWorkerBackend &backend, SpeculativeAotOps *ops,
                         at::Device device, std::vector<int> devices,
                         std::int64_t state_slots, std::int64_t verify_width,
                         Sampler *sampler, const PackageKernels *kernels)
    : EagleWorker(EagleStepConfig{&backend,ops,device,std::move(devices),state_slots,verify_width,sampler,kernels}) {}
EagleWorker::EagleWorker(EagleStepConfig config)
    : backend_(config.backend), ops_(config.ops), sampler_(config.sampler), kernels_(config.kernels),
      device_(config.device), devices_(std::move(config.devices)), state_slots_(config.state_slots),
      verify_width_(config.verify_width) {
  if (!backend_) return;
  const auto state_slots = state_slots_, verify_width = verify_width_;
  if (state_slots < 2 || verify_width < 1 || devices_.empty())
    throw std::invalid_argument("invalid EAGLE worker capacity");
  sessions_.resize(static_cast<std::size_t>(state_slots_));
  const std::int64_t speculative_batch_capacity = state_slots_ - 1;
  const auto batch_long_options =
      at::TensorOptions().device(device_).dtype(at::kLong);
  active_width_ = config.adaptive ? config.adaptive->initial_steps + 1 : verify_width_;
  if (active_width_ < 1 || active_width_ > verify_width_)
    throw std::invalid_argument("adaptive EAGLE initial width exceeds the verify width");
  for (at::Tensor &buffer : acceptance_host_) {
    buffer =
        at::empty({speculative_batch_capacity, 1 + 2 * verify_width_},
                  at::TensorOptions().dtype(at::kLong).pinned_memory(
                      is_pin_memory_available(device_)));
  }
  // Under CC a D2H copy blocks the issuing thread until its stream drains, so
  // the readback moves to the copy worker.
  if (device_.is_cuda() && is_confidential_compute())
    async_d2h_worker_ = std::make_unique<AsyncD2HCopyWorker>(device_);
  for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
    peer_ready_.push_back(std::make_unique<at::cuda::CUDAEvent>());
  }
  seq_len_ = at::zeros({state_slots_}, batch_long_options);
  last_token_ = at::zeros({state_slots_}, batch_long_options);
  (void)batch_state(active_width_);
  if (config.adaptive) {
    // Register the startup state, then build every other candidate's runtime
    // state after the target's graphs.
    const auto& adaptive = *config.adaptive;
    const AdaptiveConfig parsed = load_adaptive_config(adaptive.config);
    std::unique_ptr<AdaptiveSpecPolicy> policy;
    CostAdaptiveParams* cost = nullptr;
    if (adaptive.policy == "cost") {
      CostPolicyOptions options;
      const auto& top = parsed.config.object();
      if (const auto it = top.find("ema_alpha"); it != top.end()) options.ema_alpha = it->second.number();
      if (const auto it = top.find("probe_interval"); it != top.end()) options.probe_interval = it->second.integer();
      auto made = std::make_unique<CostAdaptiveParams>(adaptive.initial_steps, parsed,
          SpeculativeCostTable{}, options);
      cost = made.get();
      policy = std::move(made);
    } else if (adaptive.policy == "acceptance") {
      policy = std::make_unique<AdaptiveSpeculativeParams>(adaptive.initial_steps, parsed);
    } else {
      throw std::invalid_argument("unknown --speculative-adaptive-policy " + adaptive.policy);
    }
    adaptive_ = std::make_unique<AdaptiveController>(static_cast<AdaptiveSpecWorker&>(*this), std::move(policy));
    adaptive_->register_state(adaptive.initial_steps);
    for (const auto steps : adaptive_->candidate_steps())
      if (steps + 1 > verify_width_)
        throw std::invalid_argument("adaptive candidate steps exceed the EAGLE verify width");
    adaptive_->init_states(adaptive.cuda_graph_bs);
    if (cost) {
      // The recorded per-GPU table when the package has one; otherwise the
      // captured graphs' own round times (logged so they can be recorded).
      SpeculativeCostTable table;
      if (adaptive.costs) {
        table = *adaptive.costs;
      } else {
        const auto steps_list = adaptive_->candidate_steps();
        const auto buckets = adaptive.cuda_graph_bs.value_or(std::vector<std::int64_t>{});
        // Ranks time their own replays; every rank adopts rank 0's table so
        // all ranks pick the same state (-1: not captured).
        std::vector<double> flat;
        for (const auto steps : steps_list)
          for (const auto bs : buckets)
            flat.push_back(backend_->eagle_graph_round_ms(steps, bs).value_or(-1.0));
        if (!flat.empty()) {
          at::Tensor values = at::tensor(flat, at::kDouble).to(at::kFloat).to(device_);
          backend_->eagle_broadcast(values);
          const auto host = values.to(at::kDouble).cpu();
          const double* data = host.const_data_ptr<double>();
          std::size_t i = 0;
          for (const auto steps : steps_list)
            for (const auto bs : buckets)
              if (const double ms = data[i++]; ms > 0) table.round_ms[steps][bs] = ms;
        }
        std::cerr << "speculative cost table (steps -> graph batch -> round ms): "
                  << http_json::serialize_json(table.to_json()) << '\n';
      }
      if (table.round_ms.empty())
        throw std::invalid_argument("--speculative-adaptive-policy cost needs captured decode graphs");
      cost->set_costs(std::move(table));
    }
  }
}

const EagleSampleBuffers& EagleWorker::batch_state(std::int64_t width) const {
  if (const auto found = batch_states_.find(width); found != batch_states_.end())
    return found->second;
  return batch_states_.emplace(width,
      EagleSampleBuffers::allocate(state_slots_ - 1, width, device_)).first->second;
}

void EagleWorker::build_adaptive_runtime_state(std::int64_t steps, std::int64_t,
    const std::optional<std::vector<std::int64_t>>& cuda_graph_bs) {
  backend_->eagle_build_runtime_state(steps, cuda_graph_bs);
  (void)batch_state(steps + 1);
}

void EagleWorker::apply_runtime_state(std::int64_t steps) {
  if (steps + 1 == active_width_) return;
  std::cerr << "Switch adaptive runtime state: steps " << active_width_ - 1 << " -> " << steps
            << ", draft_tokens " << active_width_ << " -> " << steps + 1 << '\n';
  backend_->eagle_apply_runtime_state(steps);
  active_width_ = steps + 1;
}

bool EagleWorker::active(std::int64_t slot) const {
  return sessions_.at(slot).active;
}
std::int64_t EagleWorker::in_flight(std::int64_t slot) const {
  return sessions_.at(slot).in_flight;
}
void EagleWorker::clear(std::int64_t slot) { sessions_.at(slot) = {}; }
std::int64_t EagleWorker::max_batch() const {
  return backend_->eagle_max_batch();
}

void EagleWorker::seed(std::int64_t slot, std::int64_t length,
                       const at::Tensor &tail_token,
                       const SpeculativeDraftOutput &output,
                       SpeculativeStepState state) {
  if (tail_token.sizes() != at::IntArrayRef({1}) ||
      tail_token.scalar_type() != at::kLong || tail_token.device() != device_)
    throw std::invalid_argument("EAGLE seed requires a device int64 tail token");
  auto &session = sessions_.at(slot);
  session.active = true;
  session.seed_token_tensor = output.logits.select(0, output.logits.size(0) - 1)
                                  .argmax(-1)
                                  .to(at::kLong)
                                  .view({1});
  // Clone the owned last row. A narrow view would keep the full prefill
  // hidden/auxiliary tensors alive until the next decode.
  session.seed_hidden_states =
      output.hidden_states.narrow(0, output.hidden_states.size(0) - 1, 1).clone();
  for (at::Tensor &row : state)
    row = row.clone();
  session.seed_step_state = std::move(state);
  session.host_base = length;
  session.in_flight = 0;
  seq_len_.select(0, slot).fill_(length);
  last_token_.narrow(0, slot, 1).copy_(tail_token);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
EagleWorker::verify(const at::Tensor &candidates, const at::Tensor &logits,
                    const at::Tensor &bases, const SamplingBatchInfo *sampling,
                    const std::optional<EagleVerifyInput>& tree) const {
  if (!ops_ || candidates.device() != device_)
    throw std::invalid_argument("invalid GPU speculative acceptance inputs");
  EagleSampleInput input;
  input.candidates = candidates;
  input.max_tree_depth = tree ? tree->num_steps + 1 : candidates.size(1);
  if (tree) {
    input.retrieve_index = tree->retrieve_index;
    input.retrieve_next_token = tree->retrieve_next_token;
    input.retrieve_next_sibling = tree->retrieve_next_sibling;
  }
  auto result = eagle_sample(input, logits, bases, sampling, *ops_, sampler_,
      batch_state(candidates.size(1)), kernels_, [this](auto& predict, auto& indices, auto& counts) {
        backend_->eagle_sync_acceptance(predict, indices, counts);
      });
  return {result.predict, result.num_correct_drafts, result.accept_index};
}

std::vector<std::int64_t>
EagleWorker::committed_host_lengths(std::span<Session *const> sessions) const {
  // launch() admits at most one uncollected step per session: the newest
  // launched one, whose row step_buffer/step_entry name. Its device commit
  // advances the length by accepted + 1, as collect() does on the host.
  std::vector<std::int64_t> lengths;
  lengths.reserve(sessions.size());
  std::array<bool, 2> ready{};
  for (const Session *session : sessions) {
    std::int64_t length = session->host_base;
    if (session->in_flight > 0) {
      const std::size_t buffer = session->step_buffer;
      if (session->in_flight > 1 || !buffer_busy_[buffer])
        throw std::logic_error("speculative host length has no in-flight acceptance row");
      if (!ready[buffer]) {
        if (const auto &copy_done = acceptance_copy_done_[buffer])
          copy_done->synchronize();
        else
          acceptance_copied_[buffer].synchronize();
        ready[buffer] = true;
      }
      length += acceptance_host_[buffer].const_data_ptr<std::int64_t>()[session->step_entry] + 1;
    }
    lengths.push_back(length);
  }
  return lengths;
}

std::optional<SpeculativeStep> EagleWorker::launch(
    std::span<const std::int64_t> slots, std::size_t num_draft_tokens,
    std::span<const std::int64_t> track_slots, std::int64_t track_interval,
    const SamplingBatchInfo *sampling, const std::function<void()> &grammar_barrier) {
  if (sampling && (sampling->size() != static_cast<std::int64_t>(slots.size()) || !kernels_))
    throw std::invalid_argument("EAGLE sampling configuration does not match the step");
  // The EAGLE v2 step for `batch` requests: one draft graph, one TARGET_VERIFY
  // graph (batch x verify_width rows), the GPU acceptance, one scatter commit
  // per rank and one draft-extend graph. Every input comes from the per-slot
  // device state the previous step left (the FutureMap: committed length, last
  // token, n-gram history), so the step can launch before the host has read the
  // previous one back.
  const std::int64_t batch = static_cast<std::int64_t>(slots.size());
  // activate_step_by_batch before drafting; the scheduler's configured draft
  // count is then the startup one.
  if (adaptive_ && batch >= 1) {
    adaptive_->activate_step_by_batch(batch);
    num_draft_tokens = static_cast<std::size_t>(active_width_ - 1);
  }
  if (!ops_ || batch < 1 ||
      num_draft_tokens != static_cast<std::size_t>(active_width_ - 1) ||
      batch > max_batch() ||
      (!track_slots.empty() &&
       (track_slots.size() != slots.size() || track_interval <= 0))) {
    throw std::invalid_argument("invalid speculative step");
  }
  // This round's verify width; KV reservations always cover the widest.
  const std::int64_t kVerifyWidth = active_width_;
  const auto long_options =
      at::TensorOptions().device(device_).dtype(at::kLong);
  const auto host_int = at::TensorOptions().dtype(at::kInt);

  SpeculativeStep step;
  step.verify_width = kVerifyWidth;
  step.state_slots.assign(slots.begin(), slots.end());
  step.track_slots.assign(track_slots.begin(), track_slots.end());
  step.track_interval = track_interval;
  step.recurrent_slots.resize(slots.size());
  std::vector<Session *> sessions(slots.size());
  for (std::size_t row = 0; row < slots.size(); ++row) {
    const std::int64_t state_slot = slots[row];
    if (state_slot <= 0 || state_slot >= state_slots_)
      throw std::invalid_argument("invalid row in speculative step");
    const std::size_t slot = static_cast<std::size_t>(state_slot);
    Session &session = sessions_[slot];
    if (!session.active || !session.seed_hidden_states.defined() ||
        !backend_->eagle_sequence_ready(state_slot)) {
      throw std::logic_error("speculative sequence is not initialized");
    }
    if (session.in_flight > 1)
      throw std::logic_error("more than two speculative steps in flight");
    sessions[row] = &session;
    step.recurrent_slots[row] = backend_->eagle_recurrent_slot(state_slot);
  }
  const std::size_t buffer = next_buffer_;
  if (buffer_busy_[buffer])
    throw std::logic_error("speculative acceptance buffer is still in use");

  // KV for this step's draft, verify and extend from the device committed
  // length, which is at most the host committed length plus kVerifyWidth per
  // step still in flight (a double-buffered reserve).
  for (std::size_t row = 0; row < slots.size(); ++row) {
    const Session &session = *sessions[row];
    const std::int64_t length =
        session.host_base + verify_width_ * (session.in_flight + 1);
    if (!backend_->eagle_reserve(slots[row], length))
      return std::nullopt;
  }

  try {
    const at::Tensor state_index =
        at::tensor(std::vector<std::int64_t>(slots.begin(), slots.end()),
                   host_int)
            .to(device_, /*non_blocking=*/true);
    const at::Tensor recurrent_index =
        at::tensor(step.recurrent_slots, host_int)
            .to(device_, /*non_blocking=*/true);
    const at::Tensor slot_long = state_index.to(at::kLong);
    const at::Tensor recurrent_long = recurrent_index.to(at::kLong);
    const at::Tensor bases = seq_len_.index_select(0, slot_long);
    const at::Tensor current_tokens = last_token_.index_select(0, slot_long);

    // Draft all requests together, seeded by the previous extend.
    std::vector<at::Tensor> seeds;
    std::vector<at::Tensor> seed_hidden;
    seeds.reserve(slots.size());
    seed_hidden.reserve(slots.size());
    for (Session *session : sessions) {
      seeds.push_back(session->seed_token_tensor.view({1}));
      seed_hidden.push_back(session->seed_hidden_states);
    }
    // Merging drops the optional carry if either input lacks it. Newly admitted
    // requests can join requests that already ran extend.
    const bool has_seed_state = std::all_of(
        sessions.begin(), sessions.end(),
        [](const Session *session) { return !session->seed_step_state.empty(); });
    SpeculativeStepState seed_step_state(
        has_seed_state ? sessions.front()->seed_step_state.size() : 0);
    for (std::size_t rank = 0; rank < seed_step_state.size(); ++rank) {
      std::vector<at::Tensor> rows;
      rows.reserve(slots.size());
      for (Session *session : sessions)
        rows.push_back(session->seed_step_state.at(rank));
      seed_step_state[rank] = at::cat(rows, 0);
    }
    // Host-planned backends get the committed lengths without draining the
    // stream: the previous step's commit and draft extend keep running while
    // this step's metadata is built.
    const std::vector<std::int64_t> host_bases = backend_->eagle_needs_host_bases()
        ? committed_host_lengths(sessions) : std::vector<std::int64_t>{};
    for (std::size_t row = 0; row < slots.size(); ++row)
      ++sessions[row]->in_flight;
    const at::Tensor proposals =
        backend_->eagle_draft(at::cat(seeds, 0), bases, at::cat(seed_hidden, 0),
                         state_index, seed_step_state, num_draft_tokens, host_bases)
            .view({batch, static_cast<std::int64_t>(num_draft_tokens)});

    const auto tree = backend_->eagle_verify_input();

    // TARGET_VERIFY: each request's bonus token and its drafts.
    at::Tensor candidates = at::empty({batch, kVerifyWidth}, long_options);
    candidates.select(1, 0).copy_(current_tokens);
    candidates.narrow(1, 1, static_cast<std::int64_t>(num_draft_tokens))
        .copy_(proposals);
    const at::Tensor verify_positions = backend_->eagle_positions(
        tree && tree->positions.defined() ? tree->positions : (bases.unsqueeze(1) +
         at::arange(kVerifyWidth, long_options).unsqueeze(0))
            .flatten());
    std::optional<GrammarTree> grammar_tree;
    if (sampling && std::any_of(sampling->grammars.begin(), sampling->grammars.end(),
                                [](const auto* grammar) { return grammar != nullptr; }))
      grammar_tree.emplace(tree
          ? GrammarTree::from_device(tree->retrieve_next_token, tree->retrieve_next_sibling, candidates)
          : GrammarTree::from_linear_chain(candidates));
    EagleForwardOutput verified = backend_->eagle_verify(
        candidates.flatten(), verify_positions, state_index, recurrent_index);

    // Phase one: target forward is enqueued before resolving the preceding
    // step's grammar. Phase two: mask/accept only after its committed tokens
    // advance the FSM. The barrier never commits this step's draft branches.
    if (grammar_barrier) grammar_barrier();
    if (sampling) {
      sampling->apply_penalties_and_bias(verified.logits, kVerifyWidth, *kernels_);
      if (grammar_tree) {
        const auto& host = grammar_tree->resolve();
        if (tree)
          apply_speculative_tree_grammar(verified.logits, host, grammar_tree->next_token(),
                                        grammar_tree->next_sibling(), sampling->grammars, *kernels_);
        else
          apply_speculative_chain_grammar(verified.logits, host, sampling->grammars, *kernels_);
      }
    }
    auto [gpu_predicts, gpu_accepted, accept_index] = verify(candidates, verified.logits, bases, sampling, tree);
    const auto accepted_rows = tree ? accept_index.to(at::kLong).clamp_min(0) : at::Tensor();
    const auto compact = [&](const at::Tensor& values) {
      auto result = values.clone();
      result.view({batch, kVerifyWidth, -1}).narrow(1, 0, accepted_rows.size(1)).copy_(
          values.view({batch * kVerifyWidth, -1}).index_select(0, accepted_rows.flatten())
              .view({batch, accepted_rows.size(1), -1}));
      return result;
    };
    // (host, device) readbacks deferred to the CC copy worker.
    std::vector<std::pair<at::Tensor, at::Tensor>> host_copies;
    if (sampling && std::any_of(sampling->params.begin(), sampling->params.end(),
                                [](const auto *p) { return p->return_logprobs; })) {
      at::Tensor values = verified.logits;
      if (!sampling->is_all_greedy)
        values = values / sampling->temperatures.repeat_interleave(kVerifyWidth, 0);
      const auto logprobs = batch_invariant::log_softmax(values, -1, kernels_)
                               .clamp_(std::numeric_limits<float>::lowest());
      const auto to_host = [&](const at::Tensor &tensor) {
        auto host = at::empty(tensor.sizes(), tensor.options().device(at::kCPU).pinned_memory(
                                                  is_pin_memory_available(device_)));
        if (async_d2h_worker_) host_copies.emplace_back(host, tensor);
        else host.copy_(tensor, true);
        return host;
      };
      step.logprobs = to_host((tree ? compact(logprobs.gather(1, gpu_predicts.to(at::kLong).view({-1, 1}))) : logprobs.gather(1, gpu_predicts.to(at::kLong).view({-1, 1})))
                                 .view({batch, kVerifyWidth}));
      std::int64_t max_top = 0;
      for (const auto *p : sampling->params) {
        step.return_logprobs.push_back(p->return_logprobs);
        step.top_logprobs.push_back(p->return_logprobs ? p->top_logprobs : 0);
        max_top = std::max(max_top, step.top_logprobs.back());
      }
      if (max_top > 0) {
        auto [top_values, top_indices] = logprobs.topk(max_top, -1);
        step.top_values = to_host((tree ? compact(top_values) : top_values).view({batch, kVerifyWidth, max_top}));
        step.top_indices = to_host((tree ? compact(top_indices) : top_indices).view({batch, kVerifyWidth, max_top}));
      }
    }
    const at::Tensor accepted = gpu_accepted.to(at::kLong);
    // Backend commit consumers (including PLE history) use int64 lengths.
    // The fused kernel accepts either width; preserve that boundary.
    const at::Tensor accept_lens = accepted + 1;
    std::optional<EagleCommitOutputs> prepared;
    // A linear top-k=1 chain uses the fused commit/extend layout. Tree
    // compaction retains its separate path.
    if (!tree) {
      prepared = ops_->prepare_verify_commit_outputs(gpu_predicts.flatten(), accept_index,
          accept_lens, bases, kVerifyWidth, track_slots.empty() ? 0 : track_interval);
      step.last_correct_step = prepared->last_steps;
      step.track_step = prepared->track_steps;
    }
    const at::Tensor committed_predicts = tree ? compact(gpu_predicts) : gpu_predicts;
    const at::Tensor extend_ids = prepared ? prepared->input_ids : committed_predicts.to(at::kLong).flatten();
    const at::Tensor committed_candidates = tree ? compact(candidates) : candidates;
    at::Tensor acceptance_payload =
        at::empty({batch, 1 + 2 * kVerifyWidth}, long_options);
    acceptance_payload.select(1, 0).copy_(accepted);
    acceptance_payload.narrow(1, 1, kVerifyWidth)
        .copy_(committed_predicts.to(at::kLong));
    acceptance_payload.narrow(1, 1 + kVerifyWidth, kVerifyWidth)
        .copy_(committed_candidates);
    at::Tensor acceptance_rows = acceptance_host_[buffer].view({-1})
        .narrow(0, 0, batch * (1 + 2 * kVerifyWidth)).view({batch, 1 + 2 * kVerifyWidth});
    if (async_d2h_worker_) {
      // The async D2H worker waits for this stream's work, then copies on its
      // own stream.
      host_copies.emplace_back(acceptance_rows, acceptance_payload);
      acceptance_copy_done_[buffer] = async_d2h_worker_->submit(
          [copies = std::move(host_copies)]() mutable {
            for (auto &[host, device_tensor] : copies)
              host.copy_(device_tensor, /*non_blocking=*/true);
          });
    } else {
      acceptance_rows.copy_(acceptance_payload, /*non_blocking=*/true);
      acceptance_copied_[buffer].record(c10::cuda::getCurrentCUDAStream(device_.index()));
    }
    for (std::size_t row = 0; row < slots.size(); ++row) {
      sessions[row]->step_buffer = buffer;
      sessions[row]->step_entry = static_cast<std::int64_t>(row) * (1 + 2 * kVerifyWidth);
    }
    buffer_busy_[buffer] = true;
    next_buffer_ = 1 - buffer;
    step.buffer = buffer;

    backend_->eagle_commit_device(step, recurrent_index, recurrent_long,
                                 candidates, gpu_accepted.to(at::kInt),
                                 accept_lens, bases, accept_index);
    seq_len_.index_copy_(0, slot_long, prepared ? prepared->seq_lens : bases + accept_lens);
    last_token_.index_copy_(
        0, slot_long,
        prepared ? prepared->bonus_tokens :
            committed_predicts.to(at::kLong).gather(1, accepted.unsqueeze(1)).squeeze(1));

    // Draft extend over every verified row; row accept_len - 1 of each request
    // seeds its next proposal. Extend `predict`, the compact chain written by
    // verify_tree_greedy, rather than every raw target argmax.
    const at::Tensor seed_rows =
        prepared ? prepared->select_index :
            at::arange(0, batch * kVerifyWidth, kVerifyWidth, long_options) + accepted;
    // The draft-extend graph selects the accepted row before lm_head. Attention
    // still processes the full verify width; logits/hidden output contain only
    // one seed per request, while auxiliary state retains rows.
    EagleForwardOutput extended = backend_->eagle_extend(
        extend_ids, verify_positions,
        tree ? compact(verified.hidden_states) : verified.hidden_states, state_index, seed_rows);
    if (extended.logits.size(0) != batch ||
        extended.hidden_states.size(0) != batch)
      throw std::logic_error("draft extend did not select one seed per request");
    const at::Tensor seed_tokens =
        extended.logits.argmax(-1).to(at::kLong);
    const at::Tensor seed_hidden_states = extended.hidden_states;
    // Copy adapter-owned step state out of the shared forward workspace
    // before a later draft forward can overwrite it.
    SpeculativeStepState seed_step_states = extended.step_state;
    for (at::Tensor &rank : seed_step_states)
      rank = rank.index_select(0, seed_rows.to(rank.device(), true));
    for (std::size_t row = 0; row < slots.size(); ++row) {
      Session &session = *sessions[row];
      const std::int64_t index = static_cast<std::int64_t>(row);
      session.seed_token_tensor = seed_tokens.narrow(0, index, 1);
      session.seed_hidden_states = seed_hidden_states.narrow(0, index, 1);
      SpeculativeStepState state = seed_step_states;
      for (at::Tensor &rank : state)
        rank = rank.narrow(0, index, 1);
      session.seed_step_state = std::move(state);
    }
    // Collection truncates the rejected target/draft KV suffix and updates
    // the request's host-side sequence metadata.  Publish the step only after
    // the device commit and draft extend have finished using that suffix.
    // The next overlapped step is still launched before collection, so it can
    // execute after this event while the host processes the completed step.
    const c10::cuda::CUDAStream root_stream =
        c10::cuda::getCurrentCUDAStream(device_.index());
    for (std::size_t rank = 1; rank < devices_.size(); ++rank) {
      at::cuda::CUDAEvent &peer_ready = *peer_ready_[rank - 1];
      peer_ready.record(c10::cuda::getCurrentCUDAStream(devices_[rank]));
      peer_ready.block(root_stream);
    }
    acceptance_ready_[buffer].record(root_stream);
    return step;
  } catch (...) {
    // The device state of these slots may be mid-commit: end their MTP
    // sessions; the caller fails the requests.
    buffer_busy_[buffer] = false;
    for (std::size_t row = 0; row < slots.size(); ++row) {
      sessions[row]->in_flight = 0;
      backend_->eagle_abort(slots[row]);
      *sessions[row] = {};
    }
    throw;
  }
}

std::vector<SpeculativeModelOutput>
EagleWorker::peek(const SpeculativeStep &step,
                  std::span<const SpeculativeDecodeRequest> requests) const {
  const std::int64_t kVerifyWidth = step.verify_width ? step.verify_width : verify_width_;
  if (step.buffer >= buffer_busy_.size() ||
      requests.size() != step.state_slots.size() ||
      !buffer_busy_[step.buffer]) {
    throw std::invalid_argument("invalid speculative step collection");
  }
  acceptance_ready_[step.buffer].synchronize();
  if (const auto &copy_done = acceptance_copy_done_[step.buffer])
    copy_done->synchronize();
  const auto *acceptance_data =
      acceptance_host_[step.buffer].const_data_ptr<std::int64_t>();
  std::vector<SpeculativeModelOutput> outputs;
  outputs.reserve(requests.size());
  for (std::size_t row = 0; row < requests.size(); ++row) {
    const SpeculativeDecodeRequest &request = requests[row];
    const std::int64_t state_slot = step.state_slots[row];
    const std::size_t slot = static_cast<std::size_t>(state_slot);
    const Session &session = sessions_[slot];
    // A request that finished at the previous collection (zero remaining
    // tokens) may have emitted fewer tokens than the device committed.
    if (request.state_slot != state_slot || session.in_flight < 1 ||
        (request.remaining_generation_tokens != 0 &&
         request.current_position != session.host_base))
      throw std::logic_error("speculative step collected out of order");
    const std::int64_t *row_data =
        acceptance_data + row * static_cast<std::size_t>(1 + 2 * kVerifyWidth);
    const std::int64_t accepted = row_data[0];
    if (accepted < 0 || accepted >= kVerifyWidth) {
      throw std::runtime_error(
          "GPU speculative acceptance returned an invalid token count");
    }
    std::vector<std::uint32_t> accepted_chain(
        static_cast<std::size_t>(accepted + 1));
    for (std::size_t index = 0; index < accepted_chain.size(); ++index)
      accepted_chain[index] = static_cast<std::uint32_t>(row_data[1 + index]);
    const SpeculativeAcceptance acceptance = finalize_greedy_speculation(
        accepted_chain, static_cast<std::size_t>(accepted),
        request.remaining_generation_tokens, request.stop_token_ids,
        request.ignore_eos, request.generated_tokens_before,
        request.min_new_tokens);
    SpeculativeModelOutput output{acceptance.emitted_tokens,
                                  acceptance.accepted_draft_tokens, acceptance.stopped,
                                  false, false, accepted + 1};
    if (step.logprobs.defined() && step.return_logprobs[row]) {
      output.logprobs = step.logprobs[row];
      if (step.top_logprobs[row] > 0) {
        output.top_values = step.top_values[row].narrow(1, 0, step.top_logprobs[row]);
        output.top_indices = step.top_indices[row].narrow(1, 0, step.top_logprobs[row]);
      }
    }
    outputs.push_back(std::move(output));
  }
  return outputs;
}

std::vector<SpeculativeModelOutput>
EagleWorker::collect(const SpeculativeStep &step,
                     std::span<const SpeculativeDecodeRequest> requests) {
  auto outputs = peek(step, requests);
  const auto *data = acceptance_host_[step.buffer].const_data_ptr<std::int64_t>();
  const std::int64_t width = step.verify_width ? step.verify_width : verify_width_;
  std::vector<std::int64_t> accepted;
  for (std::size_t row = 0; row < requests.size(); ++row) {
    auto &session = sessions_.at(step.state_slots[row]);
    const auto *entry = data + row * (1 + 2 * width);
    accepted.push_back(entry[0]);
    const auto commit = entry[0] + 1;
    const auto previous = session.host_base;
    session.host_base += commit;
    --session.in_flight;
    backend_->eagle_commit_host(step, row, previous, commit,
        session.host_base + verify_width_ * session.in_flight,
        std::span<const std::int64_t>(entry + 1 + width, commit));
  }
  buffer_busy_[step.buffer] = false;
  acceptance_copy_done_[step.buffer].reset();
  // batch_result_processor: on_verify_complete_cpu(num_correct_drafts, len(reqs)).
  if (adaptive_)
    adaptive_->on_verify_complete(accepted, static_cast<std::int64_t>(requests.size()), width - 1);
  return outputs;
}

std::vector<SpeculativeModelOutput>
EagleWorker::decode_batch(std::span<const SpeculativeDecodeRequest> requests,
                          std::size_t num_draft_tokens,
                          std::span<const std::int64_t> track_slots,
                          std::int64_t track_interval) {
  if (!track_slots.empty() && track_slots.size() != requests.size())
    throw std::invalid_argument("invalid speculative batch tracking slots");
  // Launch and collect without overlap, in groups of the largest step batch.
  // Rows whose step cannot get KV come back with draft_disabled and no
  // tokens; the caller continues them on ordinary decode.
  const std::size_t group =
      static_cast<std::size_t>(std::max<std::int64_t>(max_batch(), 1));
  std::vector<SpeculativeModelOutput> outputs;
  outputs.reserve(requests.size());
  for (std::size_t begin = 0; begin < requests.size(); begin += group) {
    const auto part =
        requests.subspan(begin, std::min(group, requests.size() - begin));
    std::vector<std::int64_t> slots;
    slots.reserve(part.size());
    for (const SpeculativeDecodeRequest &request : part)
      slots.push_back(request.state_slot);
    std::optional<SpeculativeStep> step =
        launch(slots, num_draft_tokens,
               track_slots.empty() ? track_slots
                                   : track_slots.subspan(begin, part.size()),
               track_interval);
    if (!step) {
      for (std::size_t row = 0; row < part.size(); ++row)
        outputs.push_back({{}, 0, false, false, true});
      continue;
    }
    std::vector<SpeculativeModelOutput> collected = collect(*step, part);
    std::move(collected.begin(), collected.end(), std::back_inserter(outputs));
  }
  return outputs;
}

} // namespace qvac_grid
