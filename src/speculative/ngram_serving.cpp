#include "qvac_grid/speculative/ngram_generation.h"
#include "qvac_grid/speculative/external_corpus.h"

#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/model_executor/speculative_decoding.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/managers/async_d2h_copy_worker.h"

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace qvac_grid {
namespace {
NgramCorpusOptions corpus_options(const ServerArgs& args) {
  return {static_cast<std::size_t>(args.speculative_ngram_max_trie_depth),
      static_cast<std::size_t>(args.speculative_ngram_min_bfs_breadth),
      static_cast<std::size_t>(args.speculative_ngram_max_bfs_breadth),
      static_cast<std::size_t>(args.speculative_num_draft_tokens),
      args.speculative_ngram_match_type,
      static_cast<std::size_t>(args.speculative_ngram_capacity),
      static_cast<std::size_t>(args.speculative_ngram_external_sam_budget),
      static_cast<std::size_t>(args.speculative_ngram_external_corpus_max_tokens)};
}

// Documents remain separated even when a separator or a document straddles a
// transport chunk.
void load_external_corpus(NgramCorpus& corpus, const ServerArgs& args) {
  if (!args.speculative_ngram_external_corpus_path) return;
  const auto& path = *args.speculative_ngram_external_corpus_path;
  Tokenizer tokenizer(args.model_path);
  auto chunks = iter_external_corpus_chunks(path, [&](std::string_view text) {
    const auto ids = tokenizer.encode(text, false);
    return NgramTokens(ids.begin(), ids.end());
  }, static_cast<std::size_t>(args.speculative_ngram_external_corpus_max_tokens));
  const auto loaded = corpus.load_external_corpus_named(path.string(), chunks);
  corpus.commit_external_corpus_load(path.string(), loaded);
}
}  // namespace

struct NGRAMWorker::Serving {
  struct Session {
    bool active = false;
    std::int64_t host_base = 0, inflight = 0;
    at::Tensor seq_len, accept_tokens, accept_lens;
  };
  struct Result {
    bool busy = false;
    at::Tensor tokens, lengths;
    std::unique_ptr<at::cuda::CUDAEvent> ready;
    std::shared_ptr<HostCopyDone> copy_done;
  };
  Info info;
  ModelRunner& runner;
  std::int64_t width;
  std::vector<Session> sessions;
  std::array<Result, 2> results;
  std::size_t next_buffer = 0;
  std::unique_ptr<AsyncD2HCopyWorker> copy_worker;

  Serving(const ServerArgs& args, TpModelWorker& target)
      : info(target.info()), runner(target.model_runner()), width(args.speculative_num_draft_tokens),
        sessions(runner.state_slots()) {
    info.speculative.kind = Info::Speculative::Kind::kStep;
    info.speculative.num_steps = args.speculative_num_steps;
    info.speculative.eagle_topk = args.speculative_eagle_topk;
    info.speculative.num_draft_tokens = width;
    info.speculative.alloc_len_per_decode = width;
    info.speculative.prefill_features = Info::Speculative::PrefillFeatures::None;
    // Host corpus proposals do not require target hidden-state capture.
    info.image_speculative_mode = ImageSpeculativeMode::PrefillOnly;
    for (auto& result : results) result.ready = std::make_unique<at::cuda::CUDAEvent>();
    if (runner.device().is_cuda() && is_confidential_compute())
      copy_worker = std::make_unique<AsyncD2HCopyWorker>(runner.device());
  }
};

NGRAMWorker::NGRAMWorker(const ServerArgs& args, std::unique_ptr<TpModelWorker> target)
    : NGRAMWorker(corpus_options(args), target->model_runner(),
        target->info().enable_mamba_extra_buffer, args.mamba_track_interval) {
  target_ = std::move(target);
  serving_ = std::make_shared<Serving>(args, *target_);
  load_external_corpus(corpus(), args);
}
const TpModelWorker::Info& NGRAMWorker::info() const noexcept { return serving_->info; }
std::int64_t NGRAMWorker::max_speculative_step_batch() const {
  return serving_->info.max_running_requests;
}

void NGRAMWorker::extend_speculative_sequence(std::int64_t slot, std::int64_t start,
    const at::Tensor& ids, const at::Tensor&, const at::Tensor&, const at::Tensor& tail, bool seed) {
  if (!seed) return;
  auto& session = serving_->sessions.at(slot);
  TORCH_CHECK(!session.active, "NGRAM prefill session already active");
  session.active = true;
  session.host_base = start + ids.numel();
  session.seq_len = at::full({1}, session.host_base, tail.options().dtype(at::kLong));
  session.accept_tokens = at::zeros({serving_->width}, tail.options().dtype(at::kInt));
  session.accept_tokens.narrow(0, 0, 1).copy_(tail);
  session.accept_lens = at::ones({1}, tail.options().dtype(at::kInt));
}
void NGRAMWorker::extend_speculative_batch(std::span<const SpeculativePrefillRequest> requests) {
  for (const auto& r : requests)
    extend_speculative_sequence(r.state_slot, r.start, r.token_ids, r.positions,
                               r.hidden_states, r.tail_token, r.seed);
}
void NGRAMWorker::end_speculative_sequence(std::int64_t slot) {
  auto& session = serving_->sessions.at(slot);
  TORCH_CHECK(session.inflight == 0, "cannot end an in-flight NGRAM request");
  session = {};
}

std::optional<SpeculativeStep> NGRAMWorker::launch_speculative_batch(
    std::span<const SpeculativeRequestView> requests, std::size_t drafts,
    std::span<const std::int64_t> tracks, std::int64_t interval,
    const SamplingBatchInfo* sampling, const std::function<void()>& grammar_barrier) {
  auto& state = *serving_;
  const auto bs = static_cast<std::int64_t>(requests.size());
  TORCH_CHECK(bs > 0 && bs <= max_speculative_step_batch() && drafts + 1 == state.width &&
      (tracks.empty() || tracks.size() == requests.size()), "invalid NGRAM decode batch");
  auto& pending = state.results[state.next_buffer];
  TORCH_CHECK(!pending.busy, "NGRAM result buffer is still in use");
  SpeculativeStep step;
  step.buffer = state.next_buffer;
  step.verify_width = state.width;
  step.track_slots.assign(tracks.begin(), tracks.end());
  step.track_interval = interval;
  std::vector<at::Tensor> seq_lens, accepted, lengths;
  std::unordered_set<std::int64_t> unique;
  for (const auto& request : requests) {
    TORCH_CHECK(unique.insert(request.state_slot).second, "NGRAM duplicate request row");
    auto& session = state.sessions.at(request.state_slot);
    TORCH_CHECK(session.active && session.inflight < 2, "NGRAM session is not ready");
    // Scheduler has already placed this forward's verify window. The worker
    // never allocates or truncates that placement (ScheduleBatch owns it).
    if (session.host_base + state.width * (session.inflight + 1) >
        static_cast<std::int64_t>(state.runner.request_token_locations(request.state_slot).size()))
      return std::nullopt;
    step.state_slots.push_back(request.state_slot);
    step.recurrent_slots.push_back(state.runner.recurrent_state_slot(request.state_slot));
    seq_lens.push_back(session.seq_len);
    accepted.push_back(session.accept_tokens);
    lengths.push_back(session.accept_lens);
  }
  ForwardBatch forward;
  forward.forward_mode = ForwardMode::DECODE;
  forward.batch_size = bs;
  forward.device = state.runner.device();
  forward.req_pool_indices_cpu = step.state_slots;
  forward.req_pool_indices = at::tensor(step.state_slots, at::kInt).to(forward.device);
  forward.seq_lens = at::cat(seq_lens);
  const auto cpu_lengths = forward.seq_lens.to(at::kCPU, at::kLong).contiguous();
  forward.seq_lens_cpu.assign(cpu_lengths.const_data_ptr<std::int64_t>(),
                              cpu_lengths.const_data_ptr<std::int64_t>() + bs);
  forward.seq_lens_sum = std::accumulate(forward.seq_lens_cpu.begin(), forward.seq_lens_cpu.end(), std::int64_t{0});
  if (!tracks.empty())
    forward.mamba_track_indices = at::tensor(step.track_slots, at::kLong).to(forward.device);
  if (sampling) {
    forward.top_logprobs_nums.emplace();
    for (const auto* params : sampling->params) {
      step.return_logprobs.push_back(params->return_logprobs);
      step.top_logprobs.push_back(params->return_logprobs ? params->top_logprobs : 0);
      forward.return_logprob |= params->return_logprobs;
      forward.top_logprobs_nums->push_back(step.top_logprobs.back());
    }
  }
  NgramVerifyInput previous;
  previous.accept_tokens = at::cat(accepted);
  previous.accept_lens = at::cat(lengths);
  const auto result = forward_batch_generation({forward, requests, &previous, sampling, grammar_barrier});
  // Keep device sources alive through each asynchronous readback. The normal
  // path uses the scheduler stream; Confidential Computing uses its shared
  // async-copy abstraction, like the other speculative worker.
  std::vector<std::pair<at::Tensor, at::Tensor>> copies;
  const auto to_host = [&](const at::Tensor& tensor) {
    auto host = at::empty(tensor.sizes(), tensor.options().device(at::kCPU)
        .pinned_memory(is_pin_memory_available(forward.device)));
    copies.emplace_back(host, tensor);
    return host;
  };
  pending.tokens = to_host(result.next_token_ids.view({bs, state.width}).to(at::kLong));
  pending.lengths = to_host(result.accept_lens.to(at::kLong));
  if (forward.return_logprob) {
    step.logprobs = to_host(result.output.logits_output.next_token_logprobs);
    if (result.output.logits_output.next_token_top_logprobs_val.defined()) {
      step.top_values = to_host(result.output.logits_output.next_token_top_logprobs_val);
      step.top_indices = to_host(result.output.logits_output.next_token_top_logprobs_idx);
    }
  }
  for (std::int64_t row = 0; row < bs; ++row) {
    auto& session = state.sessions.at(step.state_slots[row]);
    session.seq_len = result.new_seq_lens.narrow(0, row, 1);
    session.accept_tokens = result.next_draft_input.accept_tokens.view({bs, state.width})[row];
    session.accept_lens = result.accept_lens.narrow(0, row, 1);
    ++session.inflight;
  }
  if (state.copy_worker) {
    pending.copy_done = state.copy_worker->submit([copies = std::move(copies)] {
      for (const auto& [host, device] : copies) host.copy_(device, true);
    });
  } else {
    for (const auto& [host, device] : copies) host.copy_(device, true);
  }
  pending.ready->record();
  pending.busy = true;
  state.next_buffer = 1 - state.next_buffer;
  return step;
}

std::vector<SpeculativeModelOutput> NGRAMWorker::peek_speculative_step(
    const SpeculativeStep& step, std::span<const SpeculativeDecodeRequest> requests) {
  auto& pending = serving_->results.at(step.buffer);
  TORCH_CHECK(pending.busy && requests.size() == step.state_slots.size(), "invalid NGRAM collection");
  pending.ready->synchronize();
  if (pending.copy_done) pending.copy_done->synchronize();
  std::vector<SpeculativeModelOutput> outputs;
  for (std::size_t row = 0; row < requests.size(); ++row) {
    const auto& request = requests[row];
    const auto& session = serving_->sessions.at(step.state_slots[row]);
    TORCH_CHECK(request.state_slot == step.state_slots[row] && session.inflight > 0 &&
        (!request.remaining_generation_tokens || request.current_position == session.host_base),
        "NGRAM results collected out of order");
    const auto count = pending.lengths.const_data_ptr<std::int64_t>()[row];
    TORCH_CHECK(count > 0 && count <= step.verify_width, "invalid NGRAM acceptance length");
    const auto* tokens = pending.tokens.const_data_ptr<std::int64_t>() + row * step.verify_width;
    const std::vector<std::uint32_t> chain(tokens, tokens + count);
    const auto acceptance = finalize_greedy_speculation(chain, count - 1,
        request.remaining_generation_tokens, request.stop_token_ids, request.ignore_eos,
        request.generated_tokens_before, request.min_new_tokens);
    SpeculativeModelOutput output{acceptance.emitted_tokens, acceptance.accepted_draft_tokens,
        acceptance.stopped, false, false, count};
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
std::vector<SpeculativeModelOutput> NGRAMWorker::collect_speculative_step(
    const SpeculativeStep& step, std::span<const SpeculativeDecodeRequest> requests) {
  auto outputs = peek_speculative_step(step, requests);
  for (std::size_t row = 0; row < requests.size(); ++row) {
    auto& session = serving_->sessions.at(step.state_slots[row]);
    session.host_base += outputs[row].committed_tokens;
    --session.inflight;
  }
  serving_->results.at(step.buffer).busy = false;
  serving_->results.at(step.buffer).copy_done.reset();
  return outputs;
}
std::optional<SpeculativeStep> NGRAMWorker::launch_speculative_step(
    std::span<const std::int64_t>, std::size_t, std::span<const std::int64_t>, std::int64_t) {
  throw std::logic_error("NGRAM requires ScheduleBatch request context");
}
std::vector<SpeculativeModelOutput> NGRAMWorker::speculative_decode_greedy_batch(
    std::span<const SpeculativeDecodeRequest>, std::size_t,
    std::span<const std::int64_t>, std::int64_t) {
  throw std::logic_error("NGRAM requires ScheduleBatch request context");
}
}  // namespace qvac_grid
