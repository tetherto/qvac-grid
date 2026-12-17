// The order in which SchedulerLoop launches batches and returns their
// results, with a host-only TpModelWorker. Prints one JSON object:
//   {"script": [batch launched in each epoch, or null],
//    "trace":  ["L<id>" launch / "P<id>" results returned, in order]}
// overlap_order_differential.py replays the same per-epoch batches through
// upstream's event_loop_overlap and compares the traces.
//
// usage: qvac_grid_scheduler_overlap_order_replay MODEL_DIR
// MODEL_DIR supplies the tokenizer, generation config and grammar vocabulary
// (QVAC_GRID_TEST_QWEN3_5_MODEL); the model itself is never loaded.

#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"

#include <ATen/ATen.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qvac_grid::TpModelWorker;
using qvac_grid::RequestToTokenPool;

// Token ids carry the launch that produced them: kTokenBase + launch index.
constexpr std::int64_t kTokenBase = 1000;

struct Log {
  // Launches of the current epoch: "<id> <mode>".
  std::vector<std::pair<std::int64_t, std::string>> launches;
  std::vector<std::int64_t> samples;
  std::vector<std::int64_t> collections;
  std::vector<std::pair<char, std::int64_t>> callbacks;
  std::vector<std::int64_t> prefill_launches;
  std::vector<std::int64_t> draft_launches;
  std::size_t draft_seeds = 0;
  std::size_t device_decodes = 0;
  std::size_t mixed_launches = 0;
  std::int64_t mixed_decode_rows = 0;
  std::int64_t next_launch = 0;
  int draft_pool_clears = 0;
};

class HostWorker final : public TpModelWorker {
public:
  HostWorker(std::int64_t vocab, Log &log, bool speculative_prefill = false,
             bool device_decode = false, bool mixed = false)
      : log_(log), device_decode_(device_decode) {
    info_.vocab_size = vocab;
    info_.supports_mixed_forward = mixed;
    info_.kv_page_size = 1;
    info_.kv_page_count = 16384;
    info_.recurrent_state_capacity = 32;
    info_.recurrent_chunk_size = 64;
    info_.max_running_requests = 8;
    if (speculative_prefill) {
      info_.speculative.kind = Info::Speculative::Kind::kStep;
      info_.speculative.num_draft_tokens = 2;
      info_.speculative.alloc_len_per_decode = 2;
    }
  }

  void clear_cache_pool() override { ++log_.draft_pool_clears; }
  RequestToTokenPool& request_to_token_pool() override {
    if (!request_pool_) request_pool_ = std::make_shared<RequestToTokenPool>(8,8192,at::kCPU);
    return *request_pool_;
  }
  std::shared_ptr<RequestToTokenPool> request_pool_;
  const Info &info() const noexcept override { return info_; }

  qvac_grid::ModelRunnerOutput forward(qvac_grid::ForwardBatch &batch) override {
    const std::int64_t launch = log_.next_launch++;
    log_.launches.emplace_back(launch, qvac_grid::is_decode(batch.forward_mode) ? "decode" : "extend");
    log_.callbacks.emplace_back('L', launch);
    if (!qvac_grid::is_decode(batch.forward_mode))
      log_.prefill_launches.push_back(launch);
    if (batch.forward_mode == qvac_grid::ForwardMode::MIXED) {
      ++log_.mixed_launches;
      // mix_with_running: each decode row extends one token (chunks here
      // are never one token long).
      for (const auto length : *batch.extend_seq_lens_cpu)
        log_.mixed_decode_rows += length == 1;
    }
    const std::int64_t rows = batch.batch_size;
    qvac_grid::ModelRunnerOutput output;
    // The host worker advertises captured decode buckets below. Normal-loop
    // forwards must report that same simulated dispatch, as async steps do.
    output.can_run_graph=qvac_grid::is_decode(batch.forward_mode);
    at::Tensor logits = at::zeros({rows, info_.vocab_size}, at::kFloat);
    logits.select(1, kTokenBase + launch).fill_(1.0F);
    for (const auto slot : batch.req_pool_indices_cpu)
      device_tokens_[slot] = kTokenBase + launch;
    output.logits_output.next_token_logits = logits;
    if (batch.capture_hidden_mode == qvac_grid::CaptureHiddenMode::FULL)
      output.logits_output.hidden_states = at::full(
          {batch.input_ids.numel(), 1}, kTokenBase + launch, at::kFloat);
    output.prefill_forward_calls = 1;
    output.prefill_rows = static_cast<std::uint64_t>(rows);
    return output;
  }

  std::unique_ptr<qvac_grid::Sampler::Pending>
  launch_sample(at::Tensor &logits, const qvac_grid::SamplingBatchInfo &) override {
    auto pending = std::make_unique<qvac_grid::Sampler::Pending>();
    pending->token_ids = logits.argmax(-1);
    pending->host_ids = device_decode_ ? at::full_like(pending->token_ids, -1)
                                      : pending->token_ids;
    log_.samples.push_back(pending->token_ids[0].item<std::int64_t>() - kTokenBase);
    log_.callbacks.emplace_back('S', log_.samples.back());
    return pending;
  }

  std::vector<qvac_grid::SampledToken>
  collect_sample(qvac_grid::Sampler::Pending &pending) override {
    std::vector<qvac_grid::SampledToken> tokens;
    if (device_decode_) pending.host_ids.copy_(pending.token_ids);
    const at::Tensor ids = pending.host_ids.to(at::kLong).contiguous();
    if (ids.numel())
      log_.collections.push_back(ids[0].item<std::int64_t>() - kTokenBase);
    if (ids.numel())
      log_.callbacks.emplace_back('C', ids[0].item<std::int64_t>() - kTokenBase);
    for (std::int64_t row = 0; row < ids.numel(); ++row)
      tokens.push_back({static_cast<std::uint32_t>(ids.data_ptr<std::int64_t>()[row])});
    return tokens;
  }

  void begin_external_sequence(std::int64_t, std::int64_t, std::int64_t) override {}
  void assign_kv_locations(std::int64_t, std::int64_t,
                           std::span<const std::int32_t>) override {}
  void end_kv_sequence(std::int64_t) override {}
  std::int64_t kv_sequence_length(std::int64_t) const override { return 0; }
  std::int64_t kv_page_table_entries() const override { return 0; }
  void copy_recurrent_slot(std::int64_t, std::int64_t) override {}
  void clear_recurrent_slot(std::int64_t) override {}

  std::optional<qvac_grid::DecodeStep>
  launch_decode_step(std::span<const std::int64_t> state_slots,
                     std::span<const std::int64_t> positions,
                     std::span<const std::int64_t>, std::span<const std::int64_t> track_slots,
                     const qvac_grid::SamplingBatchInfo *sampling) override {
    const std::int64_t launch = log_.next_launch++;
    log_.launches.emplace_back(launch, "decode");
    log_.callbacks.emplace_back('L', launch);
    qvac_grid::DecodeStep step;
    step.state_slots.assign(state_slots.begin(), state_slots.end());
    step.positions.assign(positions.begin(), positions.end());
    step.track_slots.assign(track_slots.begin(), track_slots.end());
    step.buffer = static_cast<std::size_t>(launch);
    if (!sampling)
      throw std::logic_error("grammar-free decode delayed sampling until collection");
    sample(step);
    return step;
  }

  bool supports_device_decode_input() const noexcept override { return device_decode_; }
  std::optional<qvac_grid::DecodeStep> launch_decode_step_from_device(
      std::span<const std::int64_t> slots, std::span<const std::int64_t> positions,
      const qvac_grid::DecodeInput &input,
      std::span<const std::int64_t> tracks,
      const qvac_grid::SamplingBatchInfo *sampling) override {
    input.validate(slots.size(), at::Device(at::kCPU));
    bool uncollected = false;
    for (std::size_t row = 0; row < slots.size(); ++row) {
      if (input.token_ids[row].item<std::int64_t>() != device_tokens_.at(slots[row]))
        throw std::runtime_error("first decode consumed a stale or reordered device token");
      uncollected |= input.host_token_ids[row].item<std::int64_t>() == -1;
    }
    if (!uncollected)
      throw std::runtime_error("first decode waited for its host input");
    ++log_.device_decodes;
    auto step = launch_decode_step(slots, positions, {}, tracks, sampling);
    step->input = input;
    return step;
  }

  void sample_decode_step(qvac_grid::DecodeStep &step,
                          const qvac_grid::SamplingBatchInfo &) override {
    throw std::logic_error("grammar-free decode sampled twice");
  }

  std::vector<qvac_grid::SampledToken>
  collect_decode_step(qvac_grid::DecodeStep &step) override {
    if (!step.sample)
      throw std::logic_error("decode step collected before it was sampled");
    if (step.input)
      for (std::size_t row = 0; row < step.state_slots.size(); ++row)
        if (step.input->host_token_ids[row].item<std::int64_t>() !=
            step.input->token_ids[row].item<std::int64_t>())
          throw std::runtime_error("first decode lost its host input ownership");
    return collect_sample(*step.sample);
  }

  std::int64_t max_decode_step_batch() const override { return 16; }

  std::optional<qvac_grid::SpeculativeStep>
  launch_speculative_step(std::span<const std::int64_t>, std::size_t,
                          std::span<const std::int64_t>, std::int64_t) override {
    return std::nullopt;
  }
  std::vector<qvac_grid::SpeculativeModelOutput>
  collect_speculative_step(const qvac_grid::SpeculativeStep &,
                           std::span<const qvac_grid::SpeculativeDecodeRequest>) override {
    throw std::logic_error("no speculation");
  }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<qvac_grid::SpeculativeModelOutput>
  speculative_decode_greedy_batch(std::span<const qvac_grid::SpeculativeDecodeRequest>,
                                  std::size_t, std::span<const std::int64_t>,
                                  std::int64_t) override {
    throw std::logic_error("no speculation");
  }
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor &ids,
                                   const at::Tensor &positions, const at::Tensor &hidden,
                                   const at::Tensor &tail, bool seed) override {
    if (!info_.speculative_enabled() || !hidden.defined() ||
        hidden.size(0) != ids.numel() || positions.numel() != ids.numel() ||
        tail.numel() != 1)
      throw std::logic_error("invalid speculative prefill");
    const auto launch = hidden[0][0].item<std::int64_t>() - kTokenBase;
    log_.draft_launches.push_back(launch);
    log_.callbacks.emplace_back('D', launch);
    if (seed) {
      if (tail.item<std::int64_t>() != kTokenBase + launch)
        throw std::logic_error("draft prefill did not consume its sampled device tail");
      ++log_.draft_seeds;
    }
  }
  void end_speculative_sequence(std::int64_t) override {}
  void extend_speculative_batch(
      std::span<const qvac_grid::SpeculativePrefillRequest> requests) override {
    for (const auto &request : requests)
      extend_speculative_sequence(request.state_slot, request.start, request.token_ids,
                                  request.positions, request.hidden_states,
                                  request.tail_token, request.seed);
  }

  qvac_grid::DecodeGraphState decode_cuda_graph_state() const override {
    qvac_grid::DecodeGraphState state;
    state.batch_sizes = {1, 2, 4, 8, 16};
    for (const std::int64_t size : state.batch_sizes)
      state.captured_graphs.push_back({qvac_grid::ForwardMode::DECODE, 1, size});
    return state;
  }
  std::size_t decode_cuda_graph_node_count(const qvac_grid::DecodeGraphKey &) const override {
    return 0;
  }
  void invalidate_decode_cuda_graphs() override {}
  bool flashinfer_allreduce_enabled() const override { return false; }
  std::uint64_t flashinfer_allreduce_calls() const override { return 0; }
  void shutdown_collectives() override {}

private:
  void sample(qvac_grid::DecodeStep &step) const {
    const auto rows = static_cast<std::int64_t>(step.state_slots.size());
    auto pending = std::make_shared<qvac_grid::Sampler::Pending>();
    pending->token_ids =
        at::full({rows}, kTokenBase + static_cast<std::int64_t>(step.buffer), at::kLong);
    pending->host_ids = pending->token_ids;
    step.sample = std::move(pending);
    for (const auto slot : step.state_slots)
      device_tokens_[slot] = kTokenBase + static_cast<std::int64_t>(step.buffer);
  }

  Info info_;
  Log &log_;
  bool device_decode_ = false;
  mutable std::map<std::int64_t, std::int64_t> device_tokens_;
};

std::int64_t vocab_size(const std::filesystem::path &model) {
  std::ifstream file(model / "config.json");
  std::stringstream text;
  text << file.rdbuf();
  std::smatch match;
  const std::string json = text.str();
  if (!std::regex_search(json, match, std::regex(R"("vocab_size"\s*:\s*(\d+))")))
    throw std::runtime_error("config.json has no vocab_size");
  return std::stoll(match[1]);
}

qvac_grid::scheduler_ipc::TokenizedGenerateReqInput request(std::string rid,
                                                            std::uint32_t first,
                                                            std::size_t length,
                                                            std::uint32_t outputs) {
  qvac_grid::scheduler_ipc::TokenizedGenerateReqInput input;
  input.request_id = std::move(rid);
  for (std::size_t index = 0; index < length; ++index)
    input.prompt_token_ids.push_back(first + static_cast<std::uint32_t>(index % 500));
  input.sampling.max_new_tokens = outputs;
  input.sampling.ignore_eos = true;
  input.sampling.temperature = 0.0;
  input.stream = true;
  return input;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    if (argc < 2 || argc > 4)
      throw std::invalid_argument("usage: qvac_grid_scheduler_overlap_order_replay MODEL_DIR "
                                  "[MODE] [--overlap-after-prefill]");
    // --overlap-after-prefill (with any mode): --disable-overlap-after-prefill.
    const bool after_prefill = std::string(argv[argc - 1]) == "--overlap-after-prefill";
    if (after_prefill) --argc;
    const std::filesystem::path model = argv[1];
    if (model.empty() || !std::filesystem::exists(model / "config.json")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_QWEN3_5_MODEL\n";
      return 0;
    }
    Log log;
    qvac_grid::SchedulerLoopConfig config;
    config.model_directory = model;
    config.device = -1;
    config.schedule.disable_overlap_schedule = argc == 3 && std::string(argv[2]) == "--normal";
    config.schedule.disable_overlap_after_prefill = after_prefill;
    config.max_sequence_length = 8192;
    // Exercise consecutive chunks, where Req::extend_range for the next
    // forward is already installed when the preceding result is consumed.
    const bool speculative_prefill = argc == 3 && std::string(argv[2]) == "--speculative-prefill";
    const bool consecutive = argc == 3 && std::string(argv[2]) == "--consecutive-prefills";
    const bool device_decode = consecutive ||
        (argc == 3 && std::string(argv[2]) == "--device-prefill-decode");
    // --mixed: --enable-mixed-chunk; B's two chunks run with A's decode.
    const bool mixed = argc == 3 && std::string(argv[2]) == "--mixed";
    const bool chunks = speculative_prefill || mixed ||
                        (argc == 3 && std::string(argv[2]) == "--chunks");
    config.chunked_prefill_size = chunks ? 128 : 8192;
    if (chunks) config.schedule.prefill_decode_interval = 0;
    config.schedule.enable_mixed_chunk = mixed;
    qvac_grid::SchedulerLoop loop(std::make_unique<HostWorker>(vocab_size(model), log,
                                                            speculative_prefill, device_decode,
                                                            mixed),
                                  config);

    // A decodes alone, B arrives while A decodes (its prefill follows A's
    // decode), then C arrives once both decode.
    using Arrival = std::pair<std::uint64_t,
                             qvac_grid::scheduler_ipc::TokenizedGenerateReqInput>;
    std::vector<Arrival> arrivals = speculative_prefill
        ? std::vector<Arrival>{{1, request("A", 100, 300, 1)},
                               {1, request("B", 700, 200, 1)},
                               {1, request("C", 1300, 120, 1)}}
        : std::vector<Arrival>{{1, request("A", 100, 300, 9)},
                               {4, request("B", 700, 200, 6)},
                               {9, request("C", 1300, 120, 4)}};
    if (consecutive) {
      // A free-running C8 wave can reach three successive prefill boundaries.
      // Keep prefill priority and test the final device handoff
      // together with already-collected tokens from both earlier batches.
      arrivals.clear();
      for (std::uint32_t row = 0; row < 8; ++row)
        arrivals.emplace_back(row == 0 ? 1 : row < 5 ? 2 : 3,
            request("row" + std::to_string(row), 100 + 500 * row, 12, 4));
    } else if (device_decode) {
      auto stopped = request("stop", 2000, 50, 9);
      stopped.sampling.ignore_eos = false;
      stopped.sampling.stop_token_ids = {kTokenBase};
      arrivals.insert(arrivals.begin() + 1,
                      {{1, request("terminal", 2500, 65, 1)}, {1, stopped}});
    }
    if (argc == 3 && std::string(argv[2]) == "--sampled-penalty") {
      for (auto &[epoch, input] : arrivals) {
        input.sampling.temperature = 0.7;
        input.sampling.top_k = 20;
        input.sampling.presence_penalty = 0.2;
        input.sampling.frequency_penalty = 0.1;
        input.sampling.repetition_penalty = 1.1;
      }
    }
    std::ostringstream script, trace;
    script << '[';
    trace << '[';
    bool first_epoch = true, first_event = true;
    const auto event = [&](char kind, std::int64_t id) {
      trace << (first_event ? "" : ",") << '"' << kind << id << '"';
      first_event = false;
    };
    std::size_t next_arrival = 0;
    std::map<std::string, std::size_t> generated;
    for (std::uint64_t epoch = 1; epoch <= 200; ++epoch) {
      while (next_arrival < arrivals.size() && arrivals[next_arrival].first == epoch) {
        if (!loop.submit(arrivals[next_arrival].second))
          throw std::runtime_error("request was not accepted");
        ++next_arrival;
      }
      if (loop.active_request_count() == 0) {
        if (next_arrival == arrivals.size())
          break;
        continue;
      }
      log.launches.clear();
      log.collections.clear();
      log.callbacks.clear();
      qvac_grid::scheduler_ipc::SchedulerStep step;
      step.epoch = epoch;
      const auto result = loop.execute_epoch(step, {});
      // Mixed chunk collects the pending batch before planning (its rows may
      // be mixed into the next batch); publication order is still checked.
      if (!config.schedule.disable_overlap_schedule && !log.launches.empty() &&
          log.launches.front().second == "extend" && !mixed) {
        for (const auto &[kind, id] : log.callbacks) {
          if (kind == 'S') break;
          if (kind == 'C')
            throw std::runtime_error("batch result collected before next prefill sample launch");
        }
        if (speculative_prefill) {
          const auto first_collection = std::find_if(
              log.callbacks.begin(), log.callbacks.end(),
              [](const auto &callback) { return callback.first == 'C'; });
          if (std::any_of(first_collection, log.callbacks.end(),
                          [](const auto &callback) { return callback.first == 'D'; }))
            throw std::runtime_error("prefill result collected before next draft extend launch");
        }
      }
      if (log.launches.size() > 1)
        throw std::runtime_error("an epoch launched more than one batch");
      // --disable-overlap-after-prefill: an earlier prefill's tokens return
      // in an epoch of their own, before the next batch is planned.
      if (after_prefill && !log.launches.empty() &&
          std::any_of(log.callbacks.begin(), log.callbacks.end(), [&](const auto &callback) {
            return callback.first == 'C' && callback.second != log.launches.front().first &&
                   std::count(log.prefill_launches.begin(), log.prefill_launches.end(),
                              callback.second) != 0;
          }))
        throw std::runtime_error("a prefill result was collected in an epoch that launched");
      for (const auto &[id, mode] : log.launches) {
        if (mode != "extend")
          continue;
        if (speculative_prefill &&
            std::count(log.draft_launches.begin(), log.draft_launches.end(), id) == 0)
          throw std::runtime_error("draft prefill was not launched with its target sample");
        if (std::count(log.samples.begin(), log.samples.end(), id) != 1)
          throw std::runtime_error("prefill sampling was not launched with its forward");
        if (!config.schedule.disable_overlap_schedule &&
            std::find(log.collections.begin(), log.collections.end(), id) !=
                log.collections.end())
          throw std::runtime_error("overlap prefill sample collected in its launch epoch");
      }
      script << (first_epoch ? "" : ",");
      first_epoch = false;
      if (log.launches.empty()) {
        script << "null";
      } else {
        script << "{\"id\":" << log.launches[0].first << ",\"mode\":\""
               << log.launches[0].second << "\"}";
        event('L', log.launches[0].first);
      }
      // The results returned by this epoch, by the launch that produced them.
      std::vector<std::int64_t> processed;
      if (result.output) {
        for (std::size_t row = 0; row < result.output->request_ids.size(); ++row) {
          if (consecutive && !after_prefill && generated[result.output->request_ids[row]] == 1 &&
              !result.output->output_token_ids[row].empty() &&
              result.output->output_token_ids[row].front() != kTokenBase + 3)
            throw std::runtime_error("first decode did not follow all three prefills");
          generated[result.output->request_ids[row]] +=
              result.output->output_token_ids[row].size();
        }
        for (const auto &tokens : result.output->output_token_ids)
          for (const std::uint32_t token : tokens) {
            const std::int64_t id = static_cast<std::int64_t>(token) - kTokenBase;
            if (id < 0 || id >= log.next_launch)
              throw std::runtime_error("returned a token no launch produced");
            if (std::find(processed.begin(), processed.end(), id) == processed.end())
              processed.push_back(id);
          }
      }
      // Middle chunks have result processing too, though their sampled
      // token is discarded. Observe collections for this chunked differential.
      if (speculative_prefill || mixed)
        processed = log.collections;
      std::sort(processed.begin(), processed.end());
      for (const std::int64_t id : processed)
        event('P', id);
    }
    if (loop.active_request_count() != 0)
      throw std::runtime_error("requests did not finish");
    for (const auto &[epoch, input] : arrivals)
      if (generated[input.request_id] !=
          (input.request_id == "stop" ? 1 : input.sampling.max_new_tokens))
        throw std::runtime_error("request " + input.request_id + " returned " +
                                 std::to_string(generated[input.request_id]) +
                                 " tokens, not its max_new_tokens");
    if (speculative_prefill && log.draft_seeds != arrivals.size())
      throw std::runtime_error("final-prefill device seeds were not produced exactly once");
    if (mixed && log.mixed_launches == 0)
      throw std::runtime_error("no mixed batch was launched");
    // With --disable-overlap-after-prefill a prefill's result is collected
    // before the next batch is planned: no decode consumes an uncollected
    // prefill token, and the early return regroups the ingress partitions.
    if (device_decode && !after_prefill && log.device_decodes == 0)
      throw std::runtime_error("first decode did not launch before prefill collection");
    if (after_prefill && log.device_decodes != 0)
      throw std::runtime_error("a decode consumed an uncollected prefill token");
    if (consecutive && !after_prefill && log.prefill_launches != std::vector<std::int64_t>{0, 1, 2})
      throw std::runtime_error("consecutive ingress partitions did not launch three prefills");
    // Load accounting is independent of --enable-metrics. Deferred prefill
    // completions must each charge their prompt once; overlapped decode
    // must retain its own launch cadence across the next epoch's launch.
    const auto load = loop.get_loads();
    std::int64_t prompt_tokens = 0;
    for (const auto& [epoch, input] : arrivals) prompt_tokens += input.prompt_token_ids.size();
    const bool decode_load_valid = speculative_prefill ||
        (!load.decode_moments.is_null() && load.decode_moments.array().size() == 6 &&
         load.decode_moments.array()[0].number() > 0 &&
         load.decode_moments.array()[5].number() > 0);
    // extend_num_tokens includes a mixed batch's decode rows.
    prompt_tokens += log.mixed_decode_rows;
    if (load.total_prefill_uncached_tokens != prompt_tokens ||
        load.total_prefill_busy_us <= 0 || !decode_load_valid)
      throw std::runtime_error(
          "load counters lost or duplicated deferred batch observations: prefill " +
          std::to_string(load.total_prefill_uncached_tokens) + "/" +
          std::to_string(prompt_tokens) + " busy_us " +
          std::to_string(load.total_prefill_busy_us) + " decode " +
          (decode_load_valid ? "valid" : "invalid"));
    if (!loop.flush_cache() || log.draft_pool_clears != 1)
      throw std::runtime_error("idle flush did not clear the draft pool exactly once");
    script << ']';
    trace << ']';
    std::cout << "{\"script\":" << script.str() << ",\"trace\":" << trace.str() << "}\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qvac_grid_scheduler_overlap_order_replay: " << error.what() << '\n';
    return 1;
  }
}
