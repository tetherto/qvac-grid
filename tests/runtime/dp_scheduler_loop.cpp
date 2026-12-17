// Real SchedulerLoop instances with independent pools, joined at both the
// scheduler vote and the simulated model collective. No weights/GPU needed.
#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "hicache_test_controller.h"

#include <ATen/Parallel.h>
#include <condition_variable>
#include <future>
#include <iostream>
#include <mutex>
#include <numeric>

using namespace qvac_grid;
namespace {
void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct Exchange {
  explicit Exchange(int size) : rows(size), seen(size) {}
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<MLPSyncBatchRow::Wire> rows;
  std::vector<bool> seen;
  std::size_t arrived = 0, leaving = 0;
  bool failed = false;
  std::vector<MLPSyncBatchRow::Wire> gather(int rank, const MLPSyncBatchRow::Wire& row) {
    std::unique_lock lock(mutex);
    const auto wait = [&](auto pred) {
      if (!cv.wait_for(lock, std::chrono::seconds(3), [&] { return failed || pred(); })) {
        failed = true;
        cv.notify_all();
      }
      if (failed) throw std::runtime_error("test collective timed out");
    };
    wait([&] { return leaving == 0; });
    check(!seen[rank], "duplicate rank in scheduler exchange");
    seen[rank] = true;
    rows[rank] = row;
    if (++arrived == rows.size()) {
      leaving = rows.size();
      cv.notify_all();
    } else wait([&] { return leaving != 0; });
    auto result = rows;
    if (--leaving == 0) {
      arrived = 0;
      std::fill(seen.begin(), seen.end(), false);
      cv.notify_all();
    }
    return result;
  }
};
struct Observed {
  ForwardMode mode;
  std::int64_t tokens;
  std::vector<std::int64_t> global;
};
class Worker : public TpModelWorker {
public:
  Worker(int rank, ParallelTopology topology, Exchange& metadata, Exchange& forward,
         std::vector<Observed>& seen, bool fault, bool overlap = false)
      : rank_(rank), topology_(topology), metadata_(metadata), forward_(forward),
        seen_(seen), fault_(fault), overlap_(overlap), pool_(8, 512, at::kCPU) {
    info_.vocab_size = 128;
    info_.kv_page_size = 1;
    info_.kv_page_count = 4096;
    info_.max_running_requests = 8;
    info_.supports_mixed_forward = true;
  }
  const Info& info() const noexcept override { return info_; }
  bool supports_dp_attention() const noexcept override { return true; }
  MLPSyncBatchInfo::Exchange dp_attention_device_exchange() override {
    // The overlap loop gathers MLP-sync metadata on the CPU group instead.
    if (overlap_) throw std::runtime_error("overlap loop used the device exchange");
    return [this](const auto& row) { return metadata_.gather(rank_, row); };
  }
  RequestToTokenPool& request_to_token_pool() override { return pool_; }
  ModelRunnerOutput forward(ForwardBatch& batch) override {
    if (fault_ && rank_ == 0) throw std::runtime_error("injected model collective failure");
    check(batch.global_num_tokens_cpu.has_value(), "forward lost global metadata");
    check(batch.global_num_tokens_cpu->size() == static_cast<std::size_t>(topology_.attn_dp_size()),
          "forward used local counts in a TP MLP");
    check(batch.global_num_tokens_cpu->at(topology_.attn_dp_rank(rank_)) == batch.num_tokens(),
          "forward local token count differs from gathered count");
    seen_.push_back({batch.forward_mode, batch.num_tokens(), *batch.global_num_tokens_cpu});
    MLPSyncBatchRow::Wire row{};
    row[0] = batch.num_tokens();
    const auto peers = forward_.gather(rank_, row);
    for (int dp = 0; dp < topology_.attn_dp_size(); ++dp)
      check(batch.global_num_tokens_cpu->at(dp) == peers[topology_.scheduler_leader(dp)][0],
            "model collective disagreed with scheduler vote");
    ModelRunnerOutput out;
    out.logits_output.next_token_logits = at::zeros({batch.batch_size, info_.vocab_size}, at::kFloat);
    if (batch.batch_size) out.logits_output.next_token_logits.select(1, 65).fill_(1);
    return out;
  }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor& logits, const SamplingBatchInfo&) override {
    auto p = std::make_unique<Sampler::Pending>(); p->host_ids = logits.argmax(-1); p->token_ids = p->host_ids; return p;
  }
  std::vector<SampledToken> collect_sample(Sampler::Pending& p) override {
    std::vector<SampledToken> result;
    for (auto id : std::span(p.host_ids.data_ptr<std::int64_t>(), p.host_ids.numel()))
      result.push_back({static_cast<std::uint32_t>(id)});
    return result;
  }
  void begin_external_sequence(std::int64_t, std::int64_t, std::int64_t) override {}
  void assign_kv_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override {}
  void end_kv_sequence(std::int64_t) override {}
  std::int64_t kv_sequence_length(std::int64_t) const override { return 0; }
  std::int64_t kv_page_table_entries() const override { return 0; }
  void copy_recurrent_slot(std::int64_t, std::int64_t) override {}
  void clear_recurrent_slot(std::int64_t) override {}
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t>,
      std::span<const std::int64_t>, std::span<const std::int64_t>,
      std::span<const std::int64_t>, const SamplingBatchInfo*) override {
    throw std::logic_error("DP overlap launched a decode step without its MLP sync");
  }
  // OverlapDecodeRelay's ForwardBatch: device-state inputs plus the synced facts.
  DecodeStep launch_dp_decode_step(const ScheduleBatch& mlp_sync,
      std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
      std::span<const std::int64_t> seeds, std::span<const std::int64_t>,
      const SamplingBatchInfo* sampling, const DecodeInput* input) override {
    check(overlap_ && !input && sampling, "unexpected DP decode step");
    check(mlp_sync.batch_size() == slots.size() && seeds.size() == slots.size(),
          "DP decode step rows differ from its sync");
    ForwardBatch batch;
    batch.forward_mode = ForwardMode::DECODE;
    batch.device = at::Device(at::kCPU);
    batch.batch_size = static_cast<std::int64_t>(slots.size());
    batch.decode_inputs_from_device = true;
    batch.input_ids = at::zeros({batch.batch_size}, at::kLong);
    batch.init_mlp_sync_fields(mlp_sync, batch.batch_size);
    check(batch.global_num_token_non_padded_cpu == batch.batch_size, "DP step host count");
    (void)forward(batch);
    ++relay_steps_;
    DecodeStep step;
    step.state_slots.assign(slots.begin(), slots.end());
    step.positions.assign(positions.begin(), positions.end());
    step.sample = std::make_shared<Sampler::Pending>();
    return step;
  }
  void sample_decode_step(DecodeStep&, const SamplingBatchInfo&) override {
    throw std::logic_error("no grammar rows delay sampling");
  }
  std::vector<SampledToken> collect_decode_step(DecodeStep& step) override {
    check(overlap_ && step.sample, "collected an unsampled decode step");
    step.sample.reset();
    return std::vector<SampledToken>(step.state_slots.size(), SampledToken{65});
  }
  std::int64_t max_decode_step_batch() const override { return overlap_ ? 8 : 0; }
  std::size_t relay_steps() const { return relay_steps_; }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>, std::size_t,
      std::span<const std::int64_t>, std::int64_t) override { throw std::logic_error("unexpected speculation"); }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest>) override { throw std::logic_error("unexpected speculation"); }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>,
      std::int64_t) override { throw std::logic_error("unexpected speculation"); }
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, bool) override { throw std::logic_error("unexpected speculation"); }
  void end_speculative_sequence(std::int64_t) override {}
  DecodeGraphState decode_cuda_graph_state() const override { return {}; }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey&) const override { return 0; }
  void invalidate_decode_cuda_graphs() override {}
  bool flashinfer_allreduce_enabled() const override { return false; }
  std::uint64_t flashinfer_allreduce_calls() const override { return 0; }
  void shutdown_collectives() override {}
protected:
  Info info_;
  int rank_;
  ParallelTopology topology_;
  Exchange& metadata_;
  Exchange& forward_;
  std::vector<Observed>& seen_;
  bool fault_;
  bool overlap_;
  std::size_t relay_steps_ = 0;
  RequestToTokenPool pool_;
};
// Exercise the real prefill-first scheduler and both active and idle draft
// launches. A mismatched round either times out or disagrees on the phase.
class SpecWorker final : public Worker {
public:
  SpecWorker(int rank, ParallelTopology topology, Exchange& metadata, Exchange& forward,
             std::vector<Observed>& seen, bool overlap)
      : Worker(rank, topology, metadata, forward, seen, false, overlap) {
    info_.speculative.kind = Info::Speculative::Kind::kStep;
    info_.speculative.num_draft_tokens = 4;
    info_.speculative.alloc_len_per_decode = 4;
  }
  void select_previous_consumer() {
    // Admission just registered the CPU fixture's empty cache tree. Inject
    // the preceding load at plan-ready, immediately before the model forward.
    register_hicache_layer_transfer_counter(&cache_events_);
    cache_events_.set_consumer(0);
  }
  bool supports_dp_speculation() const noexcept override { return true; }
  std::int64_t max_speculative_step_batch() const override { return info_.max_running_requests; }
  void set_speculative_dp_step(SpeculativeDpStep step) override {
    check(!pending_, "new speculative counts overwrote an unconsumed round");
    pending_ = std::move(step);
  }
  ModelRunnerOutput forward(ForwardBatch& batch) override {
    if (is_idle(batch.forward_mode))
      check(cache_events_.consumer_index() == -1, "idle target prefill retained a HiCache consumer");
    auto out = Worker::forward(batch);
    out.logits_output.hidden_states = at::zeros({batch.num_tokens(), 1});
    return out;
  }
  void extend_speculative_batch(std::span<const SpeculativePrefillRequest> requests) override {
    std::int64_t tokens = 0;
    for (const auto& request : requests) tokens += request.token_ids.numel();
    collective(ForwardMode::EXTEND, tokens, requests.size());
  }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> slots,
      std::size_t, std::span<const std::int64_t>, std::int64_t) override {
    if (slots.empty())
      check(cache_events_.consumer_index() == -1, "idle verify retained a HiCache consumer");
    collective(ForwardMode::TARGET_VERIFY, slots.size(), slots.size());
    SpeculativeStep step;
    step.state_slots.assign(slots.begin(), slots.end());
    return step;
  }
  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t> slots,
      std::size_t drafts, std::span<const std::int64_t> tracks, std::int64_t interval,
      const SamplingBatchInfo*, const std::function<void()>& barrier) override {
    if (barrier) barrier();
    return launch_speculative_step(slots, drafts, tracks, interval);
  }
  std::vector<SpeculativeModelOutput> collect_speculative_step(const SpeculativeStep&,
      std::span<const SpeculativeDecodeRequest> requests) override {
    std::vector<SpeculativeModelOutput> out(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      // Different shards can finish on different verify rounds. In
      // particular a multi-token accept can cross the request's length cap.
      const std::size_t accepted = topology_.attn_dp_rank(rank_) == 0 ? 3 : 1;
      out[i].committed_tokens = accepted;
      out[i].accepted_draft_tokens = accepted - 1;
      out[i].token_ids.assign(std::min(accepted, requests[i].remaining_generation_tokens), 65);
    }
    return out;
  }
private:
  LayerDoneCounter cache_events_{1, [] { return std::make_shared<hicache_test::Event>(); }};
  void collective(ForwardMode phase, std::int64_t tokens, std::int64_t logit_rows) {
    const auto shard = topology_.attn_dp_rank(rank_);
    check(pending_ && pending_->num_tokens.at(shard) == tokens &&
          pending_->num_tokens_for_logprob.at(shard) == logit_rows,
          "speculative forward lost its shard counts");
    MLPSyncBatchRow::Wire row{};
    row[0] = static_cast<int>(phase);
    row[1] = tokens;
    const auto peers = forward_.gather(rank_, row);
    for (int dp = 0; dp < topology_.attn_dp_size(); ++dp) {
      const auto& peer = peers[topology_.scheduler_leader(dp)];
      check(peer[0] == row[0] && peer[1] == pending_->num_tokens.at(dp),
            "shards disagreed on speculative phase or tokens");
    }
    seen_.push_back({phase, tokens, pending_->num_tokens});
    pending_.reset();
  }
  std::optional<SpeculativeDpStep> pending_;
};
void run(const std::filesystem::path& model, int tp, int dp, bool mixed, bool shutdown, bool fault,
         bool overlap = false, bool speculative = false) {
  const ParallelTopology topology(tp, dp);
  Exchange metadata(tp), forward(tp);
  std::vector<std::vector<Observed>> seen(tp);
  std::vector<std::unique_ptr<SchedulerLoop>> loops;
  std::vector<Worker*> workers;
  std::vector<std::size_t> finished(tp), tokens(tp), submitted(tp);
  for (int rank = 0; rank < tp; ++rank) {
    SchedulerLoopConfig c;
    c.model_directory = model; c.device = -1; c.max_sequence_length = 512;
    c.tp_rank = rank; c.tp_size = tp; c.chunked_prefill_size = 16;
    c.schedule.disable_overlap_schedule = !overlap; c.schedule.disable_cuda_graph = true;
    c.schedule.enable_mixed_chunk = mixed;
    std::unique_ptr<Worker> worker;
    if (speculative)
      worker = std::make_unique<SpecWorker>(rank, topology, metadata, forward, seen[rank], overlap);
    else
      worker = std::make_unique<Worker>(rank, topology, metadata, forward, seen[rank], fault, overlap);
    workers.push_back(worker.get());
    auto loop = std::make_unique<SchedulerLoop>(std::move(worker), c);
    // Normal scheduling uses the worker's device exchange, overlap this CPU one.
    loop->set_dp_attention(topology, [&metadata, rank, overlap](const auto& row)
        -> std::vector<MLPSyncBatchRow::Wire> {
      if (!overlap) throw std::runtime_error("normal loop used CPU exchange");
      return metadata.gather(rank, row);
    });
    loops.push_back(std::move(loop));
  }
  for (std::uint64_t epoch = 1; epoch <= 30; ++epoch) {
    for (int rank = 0; rank < tp; ++rank) {
      int shard = topology.attn_dp_rank(rank);
      const auto second_arrival = speculative ? 5u : 3u;
      if ((epoch == 2 && shard == 0) || (epoch == second_arrival && shard == dp - 1) ||
          epoch == (speculative ? 9u : 5u)) {
        scheduler_ipc::TokenizedGenerateReqInput req;
        req.request_id = "r" + std::to_string(epoch);
        req.prompt_token_ids.assign(epoch == second_arrival ? 35 : 7, 65);
        req.sampling.max_new_tokens = 6; req.sampling.ignore_eos = true;
        req.sampling.temperature = 0; req.stream = true;
        check(loops[rank]->submit(req), "request refused");
        ++submitted[rank];
      }
    }
    std::vector<std::future<RankExecution::StepResult>> results;
    for (int rank = 0; rank < tp; ++rank) results.push_back(std::async(std::launch::async, [&, rank] {
      scheduler_ipc::SchedulerStep step{epoch, {}};
      if (shutdown && epoch == 4 && topology.attn_dp_rank(rank) == dp - 1)
        step.inputs.emplace_back(scheduler_ipc::Shutdown{"one shard stops"});
      RankExecution::PlanReady ready;
      if (speculative)
        ready = [worker = static_cast<SpecWorker*>(workers[rank])](std::uint64_t, std::string_view) {
          worker->select_previous_consumer();
        };
      return loops[rank]->execute_epoch(step, std::move(ready));
    }));
    std::size_t failures = 0;
    for (int rank = 0; rank < tp; ++rank) {
      try {
        const auto r = results[rank].get();
        check(r.should_exit == (shutdown && epoch == 4), "shutdown was not unanimous");
        if (r.output) {
          for (const auto& ids : r.output->output_token_ids) tokens[rank] += ids.size();
          for (const auto& reason : r.output->finish_reasons) if (reason) {
            check(reason->kind == scheduler_ipc::FinishReasonKind::Length, "request failed");
            ++finished[rank];
          }
        }
      } catch (...) { if (!fault) throw; ++failures; }
    }
    if (fault && epoch == 2) {
      check(failures == static_cast<std::size_t>(tp), "DP model failure was swallowed");
      return;
    }
    if (shutdown && epoch == 4) {
      for (const auto& events : seen) check(events.size() == 2, "shutdown launched another model forward");
      return;
    }
  }
  bool saw_idle = false, saw_unequal = false, saw_mixed = false;
  for (int rank = 0; rank < tp; ++rank) {
    check(finished[rank] == submitted[rank], "shard did not complete its independent requests");
    check(tokens[rank] == submitted[rank] * 6, "tokens lost across shard routing");
    check(seen[rank].size() == seen[0].size(), "collective forward counts differ");
    check(loops[rank]->active_request_count() == 0, "request ownership leaked");
    for (const auto& e : seen[rank]) {
      saw_idle |= is_idle(e.mode);
      saw_mixed |= is_mixed(e.mode);
      saw_unequal |= !std::equal(e.global.begin()+1, e.global.end(), e.global.begin());
    }
  }
  check(saw_idle && saw_unequal && (!mixed || saw_mixed), "missing idle/unequal/mixed coverage");
  if (speculative) {
    bool idle_verify = false, active_verify = false;
    for (const auto& rank : seen) for (const auto& step : rank) {
      if (step.mode != ForwardMode::TARGET_VERIFY) continue;
      idle_verify |= step.tokens == 0;
      active_verify |= step.tokens > 0;
    }
    check(idle_verify && active_verify, "missing active or idle speculative verification");
  } else if (overlap) {
    // Every relay step is one of the equal per-rank collective forwards above.
    const bool relayed = std::any_of(workers.begin(), workers.end(),
                                     [](const Worker* worker) { return worker->relay_steps() > 0; });
    check(relayed, "overlap never launched a relay decode step");
  }
}
}
int main(int argc, char** argv) {
  try {
    check(argc == 2, "usage: dp_scheduler_loop MODEL");
    at::set_num_threads(1);
    for (int tp : {2, 4, 8}) for (int dp : {2, 4, 8}) if (dp <= tp) {
      run(argv[1], tp, dp, false, false, false);
      run(argv[1], tp, dp, true, false, false);
      // event_loop_overlap: CPU exchange, deferred extends, relay decode steps.
      run(argv[1], tp, dp, false, false, false, true);
      run(argv[1], tp, dp, true, false, false, true);
    }
    for (int dp : {2, 4}) for (bool overlap : {false, true})
      run(argv[1], 4, dp, false, false, false, overlap, true);
    run(argv[1], 4, 2, false, true, false);
    run(argv[1], 4, 2, false, true, false, true);
    run(argv[1], 2, 2, false, false, true);
    std::cout << "DP scheduler: 12 normal + 12 overlap load cells, shutdown (both) and "
                 "fatal forward pass\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
