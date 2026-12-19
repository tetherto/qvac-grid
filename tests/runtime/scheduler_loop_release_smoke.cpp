// SchedulerLoop over a scripted model worker: requests stop on a stop token
// while another request waits for KV, so the scheduler collects the pending
// overlapped decode step on the ready-output yield path, and the stopped
// request rides the next decode (the running batch still carries a
// finished request until its result is processed). Every release must be
// applied once: applying the yielded step's releases a second time took the
// rider's cache row, and the next decode failed with "decode row without KV".
//
// usage: qvac_grid_scheduler_loop_release_smoke <model directory> [device]
// The model directory supplies only the tokenizer and generation config; no
// weights are loaded and the worker returns scripted tokens.

#include <ATen/ATen.h>
#include <ATen/cuda/Sleep.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/managers/tp_worker.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/distributed/cpu_group.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/managers/scheduler_options.h"
#include "qvac_grid/kernels/package_kernels.h"

namespace {

using namespace qvac_grid;
std::shared_ptr<PackageKernels> hicache_test_kernels;

// At least the tokenizer's vocabulary (the grammar compiler checks it).
constexpr std::int64_t kVocab = std::int64_t{1} << 18;
constexpr std::uint32_t kStopToken = 7;
// A request's first prompt token is kFirstToken + its index.
constexpr std::uint32_t kFirstToken = 2000;

// The scripted model: every sampled token is ordinary, except that the
// requests the test names for the current epoch sample the stop token.
class ScriptedWorker final : public TpModelWorker {
 public:
  ScriptedWorker(Info info, int device, bool persistent_pool = false)
      : info_(std::move(info)), device_(at::kCUDA, static_cast<at::DeviceIndex>(device)) {
    if (persistent_pool) {
      full_ = std::make_shared<PagedAttentionKvPool>(info_.max_running_requests + 1,
          2048, info_.kv_page_size, info_.kv_page_count, 8, device_, at::kFloat,
          false, request_to_token_pool().req_to_token());
      full_->register_mha_layer(1);
      if (info_.recurrent_state_capacity > 0) {
        state_ = std::make_shared<MambaStatePool>(info_.recurrent_state_capacity, device_);
        state_->reserve_gdn_layers(1, 8, 4, 2, 4, 4, at::kFloat, at::kFloat);
        state_->register_gdn_layer(8, 4, 2, 4, 4, at::kFloat, at::kFloat);
      }
    }
  }
  HiCacheDevicePools get_hicache_device_pools() const override {
    if (!full_) throw std::logic_error("unexpected feature-off pool discovery");
    ++pool_discoveries;
    HiCacheDevicePools pools;
    pools.kernels = hicache_test_kernels;
    pools.full = HiCacheMHADevicePool{full_, {0}};
    if (state_) pools.state = HiCacheMambaDevicePool{state_, {1}};
    return pools;
  }
  mutable std::size_t pool_discoveries = 0;
  std::size_t reused_prefixes = 0;

  RequestToTokenPool& request_to_token_pool() override {
    if (!request_pool_) request_pool_ = std::make_shared<RequestToTokenPool>(info_.max_running_requests,2048,device_);
    return *request_pool_;
  }
  std::shared_ptr<RequestToTokenPool> request_pool_;
  const Info &info() const noexcept override { return info_; }
  void set_stopping(std::set<std::int64_t> requests) { stopping_ = std::move(requests); }
  [[nodiscard]] std::size_t sequences_begun() const noexcept { return sequences_begun_; }

  ModelRunnerOutput forward(ForwardBatch &batch) override {
    sampled_.clear();
    const bool extend = batch.forward_mode != ForwardMode::DECODE;
    at::Tensor input_ids;
    if (extend) input_ids = batch.input_ids.to(at::kCPU).to(at::kLong);
    std::int64_t offset = 0;
    for (std::size_t row = 0; row < batch.req_pool_indices_cpu.size(); ++row) {
      const std::int64_t slot = batch.req_pool_indices_cpu[row];
      if (extend) {
        // A sequence starting at position zero names its request by its
        // first prompt token.
        if (batch.extend_prefix_lens_cpu && (*batch.extend_prefix_lens_cpu)[row] == 0)
          request_[slot] = input_ids[offset].item<std::int64_t>() - kFirstToken;
        if (full_) {
          const auto prefix = batch.extend_prefix_lens_cpu->at(row);
          const auto count = batch.extend_seq_lens_cpu->at(row);
          const auto marker = input_ids[offset].item<float>();
          if (prefix > 0) {
            const auto locations = request_to_token_pool().req_to_token()[slot]
                .narrow(0, 0, prefix).to(at::kLong);
            // Reads go through production pool waits before validating restored bytes.
            if (!full_->gather_key(0, locations).eq(marker).all().item<bool>() ||
                !full_->gather_value(0, locations).eq(marker + 1).all().item<bool>())
              throw std::runtime_error("scheduler reused corrupt KV payload");
            if (state_) {
              const auto working = recurrent_.at(slot);
              if (!state_->gdn_convolution_state(0)[working].eq(marker + 2).all().item<bool>() ||
                  !state_->gdn_temporal_state(0)[working].eq(marker + 3).all().item<bool>())
                throw std::runtime_error("scheduler reused corrupt recurrent payload");
            }
            ++reused_prefixes;
          }
          const auto locations = request_to_token_pool().req_to_token()[slot]
              .narrow(0, prefix, count).to(at::kLong);
          const auto keys = at::full({count, 1, 8}, marker,
              at::TensorOptions().device(device_).dtype(at::kFloat));
          full_->store(0, locations, keys, keys + 1);
          if (state_) {
            const auto fill = [&](std::int64_t target) {
              state_->gdn_convolution_state(0)[target].fill_(marker + 2);
              state_->gdn_temporal_state(0)[target].fill_(marker + 3);
            };
            fill(recurrent_.at(slot));
            if (batch.mamba_track_indices_cpu && batch.mamba_track_seqlens_cpu &&
                batch.mamba_track_seqlens_cpu->at(row) >= 0)
              fill(batch.mamba_track_indices_cpu->at(row));
          }
        }
        offset += batch.extend_seq_lens_cpu ? (*batch.extend_seq_lens_cpu)[row] : 0;
      }
      sampled_.push_back(token(slot));
    }
    ModelRunnerOutput output;
    output.logits_output.next_token_logits = at::zeros(
        {batch.batch_size, kVocab}, at::TensorOptions().dtype(at::kFloat).device(device_));
    output.can_run_graph = batch.can_run_decode_cuda_graph;
    return output;
  }
  std::unique_ptr<Sampler::Pending> launch_sample(at::Tensor &, const SamplingBatchInfo &) override {
    pending_ = sampled_;
    return std::make_unique<Sampler::Pending>();
  }
  std::vector<SampledToken> collect_sample(Sampler::Pending &) override { return pending_; }

  void begin_external_sequence(std::int64_t slot, std::int64_t recurrent, std::int64_t) override {
    if (state_) recurrent_[slot] = recurrent;
    ++sequences_begun_;
    length_[slot] = 0;
  }
  void assign_kv_locations(std::int64_t slot, std::int64_t start,
                           std::span<const std::int32_t> locations) override {
    length_[slot] = std::max(length_[slot], start + static_cast<std::int64_t>(locations.size()));
  }
  void end_kv_sequence(std::int64_t slot) override {
    length_.erase(slot);
    recurrent_.erase(slot);
    request_.erase(slot);
  }
  std::int64_t kv_sequence_length(std::int64_t slot) const override {
    const auto found = length_.find(slot);
    return found == length_.end() ? 0 : found->second;
  }
  std::int64_t kv_page_table_entries() const override { return 0; }
  void copy_recurrent_slot(std::int64_t source, std::int64_t target) override {
    if (state_) state_->copy_slot(source, target);
  }
  void clear_recurrent_slot(std::int64_t slot) override {
    if (state_) state_->clear_slot(slot);
  }

  // The overlapped decode step: tokens are scripted when it is collected.
  std::optional<DecodeStep> launch_decode_step(std::span<const std::int64_t> state_slots,
                                               std::span<const std::int64_t> positions,
                                               std::span<const std::int64_t>,
                                               std::span<const std::int64_t> track_slots,
                                               const SamplingBatchInfo *) override {
    DecodeStep step;
    step.state_slots.assign(state_slots.begin(), state_slots.end());
    step.positions.assign(positions.begin(), positions.end());
    step.track_slots.assign(track_slots.begin(), track_slots.end());
    for (std::size_t row = 0; row < state_slots.size(); ++row)
      length_[state_slots[row]] = std::max(length_[state_slots[row]], positions[row] + 1);
    return step;
  }
  void sample_decode_step(DecodeStep &, const SamplingBatchInfo &) override {}
  std::vector<SampledToken> collect_decode_step(DecodeStep &step) override {
    std::vector<SampledToken> tokens;
    for (const std::int64_t slot : step.state_slots) tokens.push_back(token(slot));
    return tokens;
  }
  std::int64_t max_decode_step_batch() const override { return 8; }

  std::optional<SpeculativeStep> launch_speculative_step(std::span<const std::int64_t>,
                                                         std::size_t,
                                                         std::span<const std::int64_t>,
                                                         std::int64_t) override {
    throw std::logic_error("no speculative decoding");
  }
  std::vector<SpeculativeModelOutput> collect_speculative_step(
      const SpeculativeStep &, std::span<const SpeculativeDecodeRequest>) override {
    throw std::logic_error("no speculative decoding");
  }
  std::int64_t max_speculative_step_batch() const override { return 0; }
  std::vector<SpeculativeModelOutput> speculative_decode_greedy_batch(
      std::span<const SpeculativeDecodeRequest>, std::size_t, std::span<const std::int64_t>,
      std::int64_t) override {
    throw std::logic_error("no speculative decoding");
  }
  void extend_speculative_sequence(std::int64_t, std::int64_t, const at::Tensor &,
                                   const at::Tensor &, const at::Tensor &, const at::Tensor &,
                                   bool) override {
    throw std::logic_error("no speculative decoding");
  }
  void end_speculative_sequence(std::int64_t) override {}

  DecodeGraphState decode_cuda_graph_state() const override {
    DecodeGraphState state;
    state.batch_sizes = {1, 2, 3, 4, 5, 6, 7, 8};
    for (const std::int64_t size : state.batch_sizes)
      state.captured_graphs.push_back({ForwardMode::DECODE, 1, size});
    return state;
  }
  std::size_t decode_cuda_graph_node_count(const DecodeGraphKey &) const override { return 1; }
  void invalidate_decode_cuda_graphs() override {}
  bool flashinfer_allreduce_enabled() const override { return false; }
  std::uint64_t flashinfer_allreduce_calls() const override { return 0; }
  void shutdown_collectives() override {}

 private:
  SampledToken token(std::int64_t slot) const {
    SampledToken sampled;
    sampled.token_id = 100;
    const auto request = request_.find(slot);
    if (request != request_.end() && stopping_.contains(request->second))
      sampled.token_id = kStopToken;
    sampled.logprob = 0.0F;
    return sampled;
  }

  std::shared_ptr<PagedAttentionKvPool> full_;
  std::shared_ptr<MambaStatePool> state_;
  std::map<std::int64_t, std::int64_t> recurrent_;
  Info info_;
  at::Device device_;
  std::set<std::int64_t> stopping_;
  std::map<std::int64_t, std::int64_t> request_;
  std::map<std::int64_t, std::int64_t> length_;
  std::vector<SampledToken> sampled_;
  std::vector<SampledToken> pending_;
  std::size_t sequences_begun_ = 0;
};

struct Arrival {
  std::uint64_t epoch;
  std::int64_t prompt;
  std::uint32_t max_new_tokens;
};

struct Outcome {
  std::size_t finished = 0;
  std::size_t stopped = 0;
  std::size_t readmissions = 0;
  std::vector<std::string> errors;
};

// Requests 0-2 arrive in turn into a 64-page (1024-token) pool and decode;
// request 3 arrives later and waits for KV. Requests 0 and 1 stop in
// consecutive epochs from `first_stop`; the others run to their length.
Outcome run_case(const std::filesystem::path &model, int device, std::uint64_t first_stop) {
  const std::vector<Arrival> arrivals = {
      {1, 40, 400}, {5, 100, 400}, {9, 110, 400}, {13, 650, 100}};
  TpModelWorker::Info info;
  info.vocab_size = kVocab;
  info.kv_page_size = 16;
  info.kv_page_count = 64;
  info.recurrent_state_capacity = 32;
  info.recurrent_chunk_size = 64;
  info.max_running_requests = 8;
  SchedulerLoopConfig config;
  config.model_directory = model;
  config.device = device;
  config.max_sequence_length = 2048;
  config.chunked_prefill_size = 4096;
  config.schedule.prefill_decode_interval = 0;
  // --schedule-conservativeness: running requests reserve almost none of
  // their remaining outputs, so each arrival is admitted on its own budget.
  config.schedule.schedule_conservativeness = 0.01;
  auto owned = std::make_unique<ScriptedWorker>(info, device);
  ScriptedWorker &worker = *owned;
  SchedulerLoop loop(std::move(owned), config);
  Outcome outcome;
  std::set<std::string> terminal_requests;
  for (std::uint64_t epoch = 1; epoch < 4000 && outcome.finished < arrivals.size(); ++epoch) {
    for (std::size_t index = 0; index < arrivals.size(); ++index) {
      if (arrivals[index].epoch != epoch) continue;
      scheduler_ipc::TokenizedGenerateReqInput request;
      request.request_id = "r" + std::to_string(index);
      request.prompt_token_ids.push_back(kFirstToken + static_cast<std::uint32_t>(index));
      for (std::int64_t token = 1; token < arrivals[index].prompt; ++token)
        request.prompt_token_ids.push_back(static_cast<std::uint32_t>(10 + (token * 7) % 900));
      request.sampling.temperature = 0.0;
      request.sampling.max_new_tokens = arrivals[index].max_new_tokens;
      request.sampling.stop_token_ids = {kStopToken};
      if (!loop.submit(request)) throw std::runtime_error("submit refused");
    }
    std::set<std::int64_t> stopping;
    if (epoch == first_stop) stopping.insert(0);
    if (epoch == first_stop + 1) stopping.insert(1);
    worker.set_stopping(std::move(stopping));
    RankExecution::StepResult result;
    try {
      result = loop.execute_epoch({epoch, {}}, [](std::uint64_t, std::string_view) {});
    } catch (const std::exception& error) {
      throw std::runtime_error("first_stop=" + std::to_string(first_stop) +
                               " epoch=" + std::to_string(epoch) + ": " + error.what());
    }
    if (!result.output) continue;
    const auto &output = *result.output;
    for (std::size_t row = 0; row < output.request_ids.size(); ++row) {
      const auto &finish = output.finish_reasons[row];
      if (!finish) continue;
      if (!terminal_requests.insert(output.request_ids[row]).second)
        throw std::runtime_error("duplicate terminal output for " + output.request_ids[row]);
      if (first_stop == 1 && output.request_ids[row] == "r0" &&
          (finish->kind != scheduler_ipc::FinishReasonKind::Stop ||
           finish->matched_token_id != kStopToken))
        throw std::runtime_error("prefill stop was not preserved through the following decode: kind=" +
                                 std::to_string(static_cast<int>(finish->kind)) +
                                 " matched=" + (finish->matched_token_id ?
                                     std::to_string(*finish->matched_token_id) : "none") +
                                 " message=" + finish->message);
      ++outcome.finished;
      if (finish->kind == scheduler_ipc::FinishReasonKind::Stop &&
          finish->matched_token_id == kStopToken)
        ++outcome.stopped;
      if (finish->kind == scheduler_ipc::FinishReasonKind::Error ||
          finish->kind == scheduler_ipc::FinishReasonKind::Abort)
        outcome.errors.push_back(output.request_ids[row] + ": " + finish->message);
    }
  }
  if (outcome.finished < arrivals.size()) outcome.errors.push_back("requests did not finish");
  // A retracted request starts its sequence again when it is readmitted.
  outcome.readmissions = worker.sequences_begun() > arrivals.size()
                             ? worker.sequences_begun() - arrivals.size()
                             : 0;
  return outcome;
}

// Exhaust the free list with completed no-buffer checkpoints. Admission
// must credit evictable states in the prefill state-slot budget.
void run_recurrent_eviction_case(const std::filesystem::path &model, int device) {
  TpModelWorker::Info info;
  info.vocab_size = kVocab;
  info.kv_page_size = 1;
  info.kv_page_count = 512;
  info.recurrent_state_capacity = 4;
  info.recurrent_chunk_size = 64;
  info.enable_mamba_extra_buffer = false;
  info.max_running_requests = 1;
  SchedulerLoopConfig config;
  config.model_directory = model;
  config.device = device;
  config.max_sequence_length = 128;
  config.chunked_prefill_size = 128;
  config.schedule.prefill_decode_interval = 0;
  config.schedule.disable_overlap_schedule = true;
  SchedulerLoop loop(std::make_unique<ScriptedWorker>(info, device), config);
  std::uint64_t epoch = 1;
  for (std::uint32_t i = 0; i < 12; ++i) {
    scheduler_ipc::TokenizedGenerateReqInput req;
    req.request_id = "evict" + std::to_string(i);
    req.prompt_token_ids = {kFirstToken + i, 10, 11};
    req.sampling.temperature = 0;
    req.sampling.max_new_tokens = 1;
    if (!loop.submit(req)) throw std::runtime_error("eviction request refused");
    bool finished = false;
    for (int step = 0; step < 8; ++step) {
      auto result = loop.execute_epoch({epoch++, {}}, [](std::uint64_t, std::string_view) {});
      if (!result.output) continue;
      for (const auto &reason : result.output->finish_reasons) {
        if (!reason) continue;
        if (reason->kind != scheduler_ipc::FinishReasonKind::Length)
          throw std::runtime_error("eviction request failed");
        finished = true;
      }
      if (finished) break;
    }
    if (!finished) throw std::runtime_error("recurrent checkpoints stalled admission");
  }
  std::cout << "recurrent_eviction requests=12 status=pass\n";
}

// Production scheduler startup, host sizing, request-row ownership and DMA.
// Scripted tokens are not a checkpoint parity gate; restored payloads must be exact.
void run_hicache_case(const std::filesystem::path& model, bool enabled,
                      const std::string& policy, bool automatic, bool recurrent) {
  TpModelWorker::Info info;
  info.vocab_size = kVocab;
  info.kv_page_size = 1;
  info.kv_page_count = recurrent ? 256 : 128;
  info.recurrent_chunk_size = recurrent ? 32 : 1;
  info.recurrent_state_capacity = recurrent ? 4 : 0;
  info.max_running_requests = 1;
  std::vector<std::string> words{"scheduler-hicache", "--model-path", model.string(),
      "--artifacts", "scripted-worker", "--context-length", "128", "--chunked-prefill-size", "128",
      "--disable-overlap-schedule", "--disable-cuda-graph",
      "--hicache-write-policy", policy, "--hicache-io-backend", "direct"};
  if (enabled) words.push_back(automatic ? "--enable-hicache" : "--enable-hierarchical-cache");
  if (!automatic) { words.push_back("--hicache-ratio"); words.push_back("2.0"); }
  std::vector<char*> argv;
  for (auto& word : words) argv.push_back(word.data());
  auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
  resolve_server_arg_names(args);
  // Exercise the actual launcher -> rank -> cache configuration handoff.
  SchedulerProcessArguments process;
  process.rank = 0;
  process.world_size = 1;
  process.device = 0;
  process.server_args = deserialize_server_args(serialize_server_args(args));
  const auto config = make_scheduler_loop_config(process);
  auto owner = std::make_unique<ScriptedWorker>(info, 0, true);
  auto& worker = *owner;
  SchedulerLoop loop(std::move(owner), config);
  auto group = std::make_shared<CpuGroup>(0, 1, nullptr,
      std::vector<scheduler_ipc::Socket*>{}, std::chrono::seconds(5));
  if (enabled) {
    bool rejected = false;
    try { (void)loop.submit({}); } catch (const std::logic_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("requests admitted before cache startup");
  }
  loop.set_cpu_group(group, group);
  if (enabled) {
    bool rejected = false;
    try { loop.set_cpu_group(group, group); } catch (const std::logic_error&) { rejected = true; }
    if (!rejected) throw std::runtime_error("cache startup repeated");
  }
  std::uint64_t epoch = 1;
  const std::vector<int> markers = recurrent ? std::vector<int>{0, 0, 0, 0, 1, 1, 1, 1, 0, 0}
                                              : std::vector<int>{0, 0, 1, 1, 0, 0};
  bool saw_host_hit = false;
  for (std::size_t cycle = 0; cycle < markers.size(); ++cycle) {
    // Recurrent matching keeps the logits token and can force an earlier
    // branching checkpoint. Three aligned inserts reach selective backup
    // for both the KV prefix and its subsequently attached state. The next
    // 97-token request consumes the 96-token checkpoint; the second marker
    // forces the first off device before its final two requests.

    scheduler_ipc::TokenizedGenerateReqInput request;
    request.request_id = "host-" + std::to_string(cycle);
    const auto length = recurrent && (cycle == 3 || cycle >= 7) ? 97 : 96;
    request.prompt_token_ids.assign(length, 2000 + markers[cycle]);
    request.sampling.temperature = 0;
    request.sampling.max_new_tokens = 1;
    if (!loop.submit(request)) throw std::runtime_error("host request refused");
    bool finished = false;
    for (int step = 0; step < 32 && !finished; ++step) {
      const auto result = loop.execute_epoch({epoch++, {}}, {});
      if (!result.output) continue;
      for (const auto& metric : result.output->metrics) {
        if (metric.cached_tokens_device + metric.cached_tokens_host != metric.cached_tokens)
          throw std::runtime_error("cache tier counts do not partition the prefix");
        if (!enabled && metric.cached_tokens_host)
          throw std::runtime_error("disabled HiCache reported a host hit");
        saw_host_hit |= metric.cached_tokens_host > 0;
      }
      for (const auto& reason : result.output->finish_reasons) if (reason) {
        if (reason->kind != scheduler_ipc::FinishReasonKind::Length)
          throw std::runtime_error("host request failed: " + reason->message);
        finished = true;
      }
    }
    if (!finished) throw std::runtime_error("host request stalled");
    // Leave the final request's copy receipts for the idle predicate below.
    for (int i = 0; cycle + 1 < markers.size() && i < 3; ++i) {
      c10::cuda::device_synchronize();
      (void)loop.execute_epoch({epoch++, {}}, {});
    }
  }
  if (saw_host_hit != enabled)
    throw std::runtime_error("host load-back missing from response statistics");
  if (worker.pool_discoveries != std::size_t(enabled) ||
      worker.reused_prefixes != (recurrent ? (enabled ? 6U : 5U) : (enabled ? 4U : 3U)))
    throw std::runtime_error("scheduler cache tier mismatch: enabled=" + std::to_string(enabled) +
        " policy=" + policy + " automatic=" + std::to_string(automatic) +
        " recurrent=" + std::to_string(recurrent) + " discoveries=" +
        std::to_string(worker.pool_discoveries) + " reused=" + std::to_string(worker.reused_prefixes));
  if (loop.active_request_count() != 0)
    throw std::runtime_error("completed request still active");
  if (!loop.is_fully_idle() && loop.flush_cache())
    throw std::runtime_error("flush accepted outstanding cache transfers");
  // These are the same ordinary epochs the process loop must keep running
  // with no active requests. A completed DMA still needs its receipt retired.
  for (int i = 0; i < 32 && !loop.is_fully_idle(); ++i) {
    c10::cuda::device_synchronize();
    (void)loop.execute_epoch({epoch++, {}}, {});
  }
  if (!loop.is_fully_idle() || !loop.flush_cache())
    throw std::runtime_error("idle host cache did not flush after completion");
  std::cout << "scheduler_hicache enabled=" << enabled << " policy=" << policy
            << " automatic=" << automatic << " recurrent=" << recurrent << " reused_prefixes=" << worker.reused_prefixes << " pass\n";
}

// Native deviation (HiCache admission reopening): a request refused while a
// just-submitted write-through backup locks the KV it needs is admitted once
// that backup's receipt retires, while the other request still decodes; it
// does not wait for a running request to finish.
void run_hicache_reopen_case(const std::filesystem::path& model) {
  TpModelWorker::Info info;
  info.vocab_size = kVocab;
  info.kv_page_size = 1;
  info.kv_page_count = 128;
  info.recurrent_chunk_size = 1;
  info.recurrent_state_capacity = 0;
  info.max_running_requests = 2;
  std::vector<std::string> words{"scheduler-hicache-reopen", "--model-path", model.string(),
      "--artifacts", "scripted-worker", "--context-length", "128", "--chunked-prefill-size", "128",
      "--disable-overlap-schedule", "--disable-cuda-graph", "--prefill-decode-interval", "0",
      "--hicache-write-policy", "write_through", "--hicache-io-backend", "direct",
      "--enable-hierarchical-cache", "--hicache-ratio", "2.0"};
  std::vector<char*> argv;
  for (auto& word : words) argv.push_back(word.data());
  auto args = parse_server_args(static_cast<int>(argv.size()), argv.data());
  resolve_server_arg_names(args);
  SchedulerProcessArguments process;
  process.rank = 0;
  process.world_size = 1;
  process.device = 0;
  process.server_args = deserialize_server_args(serialize_server_args(args));
  SchedulerLoop loop(std::make_unique<ScriptedWorker>(info, 0, true), make_scheduler_loop_config(process));
  const auto single = std::make_shared<CpuGroup>(0, 1, nullptr,
      std::vector<scheduler_ipc::Socket*>{}, std::chrono::seconds(5));
  loop.set_cpu_group(single, single);
  const auto submit = [&](const std::string& id, std::size_t length, std::uint32_t marker,
                          std::uint32_t max_new) {
    scheduler_ipc::TokenizedGenerateReqInput request;
    request.request_id = id;
    request.prompt_token_ids.assign(length, kFirstToken + marker);
    request.sampling.temperature = 0;
    request.sampling.max_new_tokens = max_new;
    if (!loop.submit(request)) throw std::runtime_error("reopen request refused: " + id);
  };
  std::uint64_t epoch = 1;
  std::map<std::string, std::size_t> tokens;
  std::set<std::string> finished;
  const auto step = [&] {
    const auto result = loop.execute_epoch({epoch++, {}}, {});
    if (!result.output) return;
    for (std::size_t i = 0; i < result.output->request_ids.size(); ++i) {
      const auto& id = result.output->request_ids[i];
      tokens[id] += result.output->output_token_ids[i].size();
      if (result.output->finish_reasons[i]) finished.insert(id);
    }
  };
  // The first request fills three quarters of the pool; its insert queues a
  // write-through backup that locks its KV until the receipt retires.
  submit("reopen-a", 96, 0, 1);
  for (int i = 0; i < 16 && !finished.contains("reopen-a"); ++i) step();
  if (!finished.contains("reopen-a")) throw std::runtime_error("reopen: first request stalled");
  // The next pass submits that backup; the second request fits beside the
  // locked KV, the third is refused for memory. The copy waits behind work
  // on the current stream, so its receipt is still pending when the pass
  // admits (a copy this small otherwise retires before the poll).
  submit("reopen-b", 4, 1, 12);
  submit("reopen-c", 4, 2, 12);
  at::cuda::sleep(500'000'000);
  step();
  if (!tokens.contains("reopen-b") || tokens.contains("reopen-c"))
    throw std::runtime_error("reopen: the locked KV did not refuse the third request");
  // Once the copy is done, one step retires the receipt and admits it.
  c10::cuda::device_synchronize();
  step();
  if (!tokens.contains("reopen-c") || finished.contains("reopen-b"))
    throw std::runtime_error("reopen: a retired write-through lock did not reopen admission");
  for (int i = 0; i < 64 && finished.size() < 3; ++i) step();
  if (finished.size() != 3) throw std::runtime_error("reopen: requests stalled");
  for (int i = 0; i < 32 && !loop.is_fully_idle(); ++i) {
    c10::cuda::device_synchronize();
    (void)loop.execute_epoch({epoch++, {}}, {});
  }
  // Native deviation (flush keeps the allocator cache): a block freed before the
  // flush stays cached, so the next prefill does not cudaMalloc it again.
  const auto reserved = [] {
    return c10::cuda::CUDACachingAllocator::getDeviceStats(0)
        .reserved_bytes[static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE)]
        .current;
  };
  (void)at::empty({64 << 20}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA, 0));
  c10::cuda::device_synchronize();
  const auto reserved_before = reserved();
  if (!loop.is_fully_idle() || !loop.flush_cache())
    throw std::runtime_error("reopen: host cache did not drain");
  if (reserved() != reserved_before)
    throw std::runtime_error("reopen: flush_cache released cached allocator blocks: " +
                             std::to_string(reserved_before) + " -> " +
                             std::to_string(reserved()) + " bytes");
  std::cout << "scheduler_hicache_reopen pass\n";
}

}  // namespace

int main(int argc, char **argv) {
  if (argc > 1 && std::string(argv[1]) == "--hicache") {
    const char* model = std::getenv("QVAC_GRID_TEST_TOKENIZER_DIR");
    const char* package_path = std::getenv("QVAC_GRID_TEST_MHA_KERNEL_PACKAGE");
    if (!package_path || !std::filesystem::is_regular_file(std::filesystem::path(package_path) / "manifest.json") ||
        !model || !std::filesystem::exists(std::filesystem::path(model) / "tokenizer.json") ||
        c10::cuda::device_count() < 1) return 77;
    const auto directory = std::filesystem::path(package_path);
    auto package = std::make_shared<AotKernelPackage>(
        KernelManifest::from_file(directory / "manifest.json"), directory);
    package->preflight(package->manifest().architectures().front(), AotKernelPackage::device_target(0), 1);
    hicache_test_kernels = std::make_shared<PackageKernels>(std::move(package), 0);
    for (bool enabled : {false, true})
      for (const std::string policy : {"write_through", "write_through_selective", "write_back"})
        for (bool automatic : {false, true})
          for (bool recurrent : {false, true})
            run_hicache_case(model, enabled, policy, automatic, recurrent);
    run_hicache_reopen_case(model);
    return 0;
  }
  if (argc < 2 || !std::filesystem::exists(std::filesystem::path(argv[1]) / "tokenizer.json")) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: missing model directory with tokenizer.json\n";
    return 0;
  }
  if (c10::cuda::device_count() < 1) {
    std::cout << "QVAC_GRID_TEST_SKIPPED: no CUDA device\n";
    return 0;
  }
  const int device = argc > 2 ? std::atoi(argv[2]) : 0;
  const std::uint64_t first = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1;
  const std::uint64_t last = argc > 4 ? std::strtoull(argv[4], nullptr, 10) : 300;
  run_recurrent_eviction_case(argv[1], device);
  std::size_t cases = 0, failures = 0, retracted = 0, stopped = 0;
  for (std::uint64_t first_stop = first; first_stop <= last; ++first_stop) {
    ++cases;
    const Outcome outcome = run_case(argv[1], device, first_stop);
    retracted += outcome.readmissions > 0 ? 1U : 0U;
    stopped += outcome.stopped == 2 ? 1U : 0U;
    if (!outcome.errors.empty()) {
      ++failures;
      std::cerr << "first_stop=" << first_stop << " readmissions=" << outcome.readmissions;
      for (const std::string &error : outcome.errors) std::cerr << " | " << error;
      std::cerr << '\n';
    }
  }
  std::cout << "scheduler_loop_release cases=" << cases << " retracted=" << retracted
            << " both_stopped=" << stopped << " failures=" << failures << '\n';
  return failures == 0 ? 0 : 1;
}
