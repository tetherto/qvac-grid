#include "qvac_grid/managers/scheduler_engine.h"

#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/managers/finish_state.h"
#include "qvac_grid/managers/request_manager.h"
#include "qvac_grid/managers/scheduler_launcher.h"
#include "qvac_grid/sampling/sampling_backend.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/speculative/external_corpus.h"
#include "qvac_grid/entrypoints/http_intake.h"
#include <array>
#include "qvac_grid/observability/metrics_collector.h"

#include <unistd.h>

#include <atomic>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
#include <random>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

namespace ipc = scheduler_ipc;

GenerationFinishReason translate_finish_reason(const ipc::FinishReason &reason) {
  GenerationFinishReason result;
  switch (reason.kind) {
  case ipc::FinishReasonKind::Stop:
    result.kind = GenerationFinishReasonKind::Stop;
    break;
  case ipc::FinishReasonKind::Length:
    result.kind = GenerationFinishReasonKind::Length;
    break;
  case ipc::FinishReasonKind::Abort:
    result.kind = GenerationFinishReasonKind::Abort;
    break;
  case ipc::FinishReasonKind::Error:
    result.kind = GenerationFinishReasonKind::Error;
    break;
  }
  result.matched_token_id = reason.matched_token_id;
  result.message = reason.message;
  result.matched_str = reason.matched_str;
  result.status_code = reason.status_code;
  result.err_type = reason.err_type;
  return result;
}

}  // namespace

class SchedulerEngine::Impl final {
public:
  explicit Impl(Options options)
      : generation_config_(GenerationConfig::from_model_directory(options.model_directory)),
        radix_cache_(options.radix_cache),
        request_id_prefix_(std::move(options.request_id_prefix)),
        initial_result_(std::move(options.initial_result)),
        metrics_(options.server_args.enable_metrics ? std::make_unique<TokenizerMetricsCollector>(
            options.server_args.served_model_name.empty() ? options.model_directory.string()
                : options.server_args.served_model_name, options.server_args.enable_priority_scheduling) : nullptr),
        requests_([this](const GenerationResult& result) { if (metrics_) metrics_->observe_output(result); }) {
    if (metrics_) scheduler_metrics_ = std::make_unique<SchedulerMetricsCollector>(
        options.server_args.served_model_name.empty() ? options.model_directory.string()
            : options.server_args.served_model_name, options.server_args.enable_priority_scheduling,
        scheduler_metric_ranks(ParallelTopology(options.parallel_config.tp_size,
            options.parallel_config.attn_dp_size, options.parallel_config.ep_size)));
    SchedulerProcessGroup::Options process;
    process.architecture = std::move(options.architecture);
    process.parallel_config = std::move(options.parallel_config);
    process.server_args = std::move(options.server_args);
    // DataParallelController settings, resolved by handle_load_balance_method.
    if (process.parallel_config.attn_dp_size > 1) {
      process.load_balance_method =
          parse_load_balance_method(process.server_args.load_balance_method);
      process.enable_dp_attention_local_control_broadcast =
          process.server_args.enable_dp_attention_local_control_broadcast;
    }
    process.deterministic_inference = options.deterministic_inference;
    process.schedule = options.schedule;
    process.sampling_backend =
        resolve_sampling_backend(options.sampling_backend, options.deterministic_inference);
    // server_args random_seed: random.randint(0, 1 << 30) unless set; every
    // rank's Sampler starts from it.
    if (options.random_seed) {
      process.random_seed = *options.random_seed;
    } else {
      std::random_device entropy;
      process.random_seed =
          std::uniform_int_distribution<std::uint64_t>(0, std::uint64_t{1} << 30)(entropy);
    }
    random_seed_ = process.random_seed;
    server_args_ = process.server_args;
    sampling_backend_ = process.sampling_backend;
    std::cerr << process.architecture << " scheduler processes: random_seed="
              << process.random_seed << " sampling_backend="
              << (process.sampling_backend == SamplingBackend::kPyTorch ? "pytorch"
                                                                        : "flashinfer")
              << '\n';
    process.consensus_timeout = options.consensus_timeout;
    process.startup_timeout = options.startup_timeout;
    tokenizer_ = std::make_unique<Tokenizer>(options.model_directory);
    processes_ = std::make_unique<SchedulerProcessGroup>(
        std::move(process),
        SchedulerProcessGroup::Callbacks{
            [this](ipc::BatchTokenIDOutput output) {
              last_receive_.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                  std::memory_order_release);
              dispatch_output(std::move(output));
            },
            [this](const std::string &message) {
              {
                std::lock_guard<std::mutex> lock(failure_mutex_);
                if (failure_.empty())
                  failure_ = message;
              }
              failed_.store(true, std::memory_order_release);
              requests_.fail_all(message);
            },
            [this] { requests_.stop(); }});
    const ipc::PoolCapacities capacities = processes_->pool_capacities();
    initial_result_.request_pool_capacity =
        static_cast<std::size_t>(capacities.request_pool_capacity);
    initial_result_.kv_page_size = capacities.kv_page_size;
    initial_result_.kv_page_count = capacities.kv_page_count;
    initial_result_.mamba_state_capacity =
        capacities.recurrent_state_capacity;
  }

  std::uint64_t random_seed_ = 0;
  ServerArgs server_args_;
  SamplingBackend sampling_backend_ = SamplingBackend::kFlashInfer;
  std::atomic<std::chrono::steady_clock::rep> last_receive_{0};
  std::atomic<bool> failed_{false};
  mutable std::mutex failure_mutex_;
  std::string failure_;
  std::mutex probe_mutex_;
  std::string stale_probe_;

  ~Impl() {
    processes_->shutdown();
    requests_.fail_all("the scheduler processes shut down");
  }

  RequestId submit(GenerationRequest request,
                   std::vector<ipc::TokenizedGenerateReqInput> *batch = nullptr) {
    if (processes_->shutting_down())
      throw std::runtime_error("the scheduler processes are shutting down");
    if (request.request_id.empty())
      request.request_id = request_id_prefix_ + "-" + std::to_string(::getpid()) + "-" +
                           std::to_string(next_request_id_.fetch_add(1));

    const ResolvedSamplingParameters resolved = generation_config_.resolve(request.sampling);
    ipc::TokenizedGenerateReqInput wire;
    wire.request_id = request.request_id;
    wire.prompt_token_ids = request.prompt_token_ids;
    wire.mm_inputs = std::move(request.mm_inputs);
    wire.sampling.max_new_tokens = request.max_new_tokens;
    wire.sampling.min_new_tokens = resolved.min_new_tokens;
    wire.sampling.ignore_eos = resolved.ignore_eos;
    wire.sampling.temperature = resolved.temperature;
    wire.sampling.top_k = resolved.top_k;
    wire.sampling.top_p = resolved.top_p;
    wire.sampling.min_p = resolved.min_p;
    wire.sampling.repetition_penalty = resolved.repetition_penalty;
    wire.sampling.presence_penalty = resolved.presence_penalty;
    wire.sampling.frequency_penalty = resolved.frequency_penalty;
    wire.sampling.seed = resolved.seed;
    wire.sampling.return_logprobs = resolved.return_logprobs;
    wire.sampling.top_logprobs = resolved.top_logprobs;
    wire.sampling.constraint_kind = resolved.constraint_kind;
    wire.sampling.constraint = resolved.constraint;
    wire.sampling.require_reasoning = resolved.require_reasoning;
    for (const auto &[token, bias] : resolved.logit_bias) {
      if (token > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("logit_bias token ID is out of range");
      wire.sampling.logit_bias_token_ids.push_back(static_cast<std::uint32_t>(token));
      wire.sampling.logit_bias_values.push_back(bias);
    }
    wire.sampling.stop_token_ids.reserve(resolved.stop_token_ids.size());
    for (const std::int64_t token : resolved.stop_token_ids) {
      if (token < 0 || token > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("stop_token_ids contains an invalid token ID");
      wire.sampling.stop_token_ids.push_back(static_cast<std::uint32_t>(token));
    }
    // Stop strings and their longest token length.
    wire.sampling.stop_strs = resolved.stop_strs;
    wire.sampling.stop_regex_strs = resolved.stop_regex_strs;
    wire.sampling.stop_regex_max_len = resolved.stop_regex_max_len;
    if (!resolved.stop_strs.empty()) {
      std::lock_guard<std::mutex> lock(tokenizer_mutex_);
      wire.sampling.stop_str_max_len = static_cast<std::uint32_t>(stop_str_max_len(
          resolved.stop_strs,
          [&](const std::string &stop) { return tokenizer_->encode(stop).size(); }));
    }
    wire.priority = request.priority;
    wire.routing_key = request.routing_key;
    wire.routed_dp_rank = request.routed_dp_rank;
    wire.cacheable = request.cacheable && radix_cache_;
    wire.stream = request.stream;
    wire.logprob_start_len = request.logprob_start_len;
    ipc::validate(wire);

    GenerationResult initial = initial_result_;
    initial.request_id = request.request_id;
    initial.prompt_token_ids = request.prompt_token_ids;
    initial.radix_cache_enabled = radix_cache_;
    RequestManager::StopPrefixPredicate stop_prefix;
    if (request.stream && !wire.sampling.stop_strs.empty()) {
      stop_prefix = [this, stops = wire.sampling.stop_strs,
                     tail_len = static_cast<std::size_t>(std::max<std::int64_t>(
                         wire.sampling.stop_str_max_len, wire.sampling.stop_regex_max_len)) + 1]
                    (std::span<const std::uint32_t> ids) {
        const auto tail = ids.last(std::min(ids.size(), tail_len));
        std::lock_guard<std::mutex> lock(tokenizer_mutex_);
        return check_match_stop_str_prefix(
            tokenizer_->decode(std::vector<std::uint32_t>(tail.begin(), tail.end()), false), stops);
      };
    }
    requests_.add(std::move(initial), request.stream, std::move(stop_prefix));
    if (metrics_) metrics_->register_request(request);
    try {
      if (batch)
        batch->push_back(std::move(wire));
      else
        processes_->send(wire);
    } catch (...) {
      requests_.remove(request.request_id);
      if (metrics_) metrics_->remove_request(request.request_id);
      throw;
    }
    return request.request_id;
  }

  std::vector<RequestId> submit_batch(std::vector<GenerationRequest> requests) {
    if (requests.empty())
      return {};
    ipc::BatchTokenizedGenerateReqInput batch;
    std::vector<RequestId> ids;
    batch.batch.reserve(requests.size());
    ids.reserve(requests.size());
    try {
      for (auto &request : requests)
        ids.push_back(submit(std::move(request), &batch.batch));
      ipc::validate(batch);
      processes_->send(ipc::Message{std::move(batch)});
    } catch (...) {
      for (const auto &id : ids) {
        requests_.remove(id);
        if (metrics_) metrics_->remove_request(id);
      }
      throw;
    }
    return ids;
  }

  bool abort(std::string_view request_id) {
    const std::string id(request_id);
    try {
      return requests_.abort(id, [&] {
        processes_->send(ipc::AbortReq{id, false});
        if (metrics_) metrics_->observe_one_aborted_request();
      });
    } catch (const std::exception &error) {
      requests_.fail_all(std::string("failed to send cancellation: ") + error.what());
      throw;
    }
  }

  void abort_request(std::string_view rid, bool abort_all) {
    if (abort_all) {
      processes_->send(ipc::AbortReq{"", true});
      if (metrics_) metrics_->observe_one_aborted_request();
    }
    else if (!rid.empty()) (void)abort(rid);
  }

  std::optional<GenerationEvent> wait_event(std::chrono::milliseconds timeout) {
    return requests_.wait_event(timeout);
  }

  GenerationResult wait(std::string_view request_id) {
    GenerationResult result = requests_.wait(request_id);
    std::lock_guard<std::mutex> lock(tokenizer_mutex_);
    result.text = tokenizer_->decode(result.output_token_ids, true);
    return result;
  }

  std::vector<std::uint32_t> encode(std::string_view prompt) const {
    std::lock_guard<std::mutex> lock(tokenizer_mutex_);
    return tokenizer_->encode(prompt);
  }

  std::size_t worker_count() const noexcept { return processes_->size(); }
  std::vector<std::int64_t> process_ids() const { return processes_->process_ids(); }
  bool supports_input_logprobs() const noexcept { return processes_->supports_input_logprobs(); }

  // Fields the launcher left "auto": the adapter's resolution (the engine's
  // server arguments), else rank 0's (Ready).
  void publish_resolved_server_args(ServerArgs& args) const {
    const ipc::RankResolvedArgs rank = processes_->resolved_args();
    const auto pick = [](std::string& value, std::string_view unset,
                         const std::string& adapter, const std::string& resolved) {
      if (value != unset) return;
      if (!adapter.empty() && adapter != unset) value = adapter;
      else if (!resolved.empty()) value = resolved;
    };
    pick(args.attention_backend, "", server_args_.attention_backend, rank.attention_backend);
    pick(args.moe_runner_backend, "", server_args_.moe_runner_backend, rank.moe_runner_backend);
    pick(args.kv_cache_dtype, "auto", server_args_.kv_cache_dtype, rank.kv_cache_dtype);
    if (args.mem_fraction_static == 0.)
      args.mem_fraction_static = server_args_.mem_fraction_static != 0.
          ? server_args_.mem_fraction_static : rank.mem_fraction_static;
    if (args.chunked_prefill_size == 0)
      args.chunked_prefill_size = server_args_.chunked_prefill_size != 0
          ? server_args_.chunked_prefill_size : rank.chunked_prefill_size;
    if (!args.swa_full_tokens_ratio) args.swa_full_tokens_ratio = server_args_.swa_full_tokens_ratio;
    if (args.page_size == 0) args.page_size = processes_->pool_capacities().kv_page_size;
    if (!args.random_seed) args.random_seed = random_seed_;
    if (args.sampling_backend.empty())
      args.sampling_backend = sampling_backend_ == SamplingBackend::kPyTorch ? "pytorch" : "flashinfer";
  }

  FlushCacheResult flush_cache(double timeout_s) {
    ipc::FlushCacheReqOutput reply = processes_->flush_cache(timeout_s);
    return {reply.success, std::move(reply.message)};
  }
  AddExternalCorpusReqOutput add_external_corpus(AddExternalCorpusReqInput req) {
    if (server_args_.speculative_algorithm != "NGRAM")
      return {false, "", "Ngram speculative decoding is not enabled."};
    try {
      if (req.corpus_id.empty()) {
        std::random_device entropy;
        std::array<unsigned char, 16> bytes;
        for (auto& byte : bytes) byte = static_cast<unsigned char>(entropy());
        bytes[6] = (bytes[6] & 15) | 64; bytes[8] = (bytes[8] & 63) | 128;
        for (auto byte : bytes) { req.corpus_id += "0123456789abcdef"[byte >> 4]; req.corpus_id += "0123456789abcdef"[byte & 15]; }
      }
      bool truncated = false;
      const auto max_tokens = static_cast<std::size_t>(server_args_.speculative_ngram_external_corpus_max_tokens);
      const auto encode = [&](std::string_view text) {
        std::lock_guard lock(tokenizer_mutex_);
        const auto ids = tokenizer_->encode(text, false);
        return NgramTokens(ids.begin(), ids.end());
      };
      std::vector<NgramTokens> chunks;
      if (req.file_path) {
        auto source = iter_external_corpus_chunks(*req.file_path, encode, max_tokens);
        while (auto chunk = source()) chunks.push_back(std::move(*chunk));
      } else if (req.documents) {
        std::size_t total = 0;
        bool previous = false;
        for (const auto& doc : *req.documents) {
          if (doc.empty()) continue;
          auto tokens = encode(doc);
          if (tokens.empty()) continue;
          if (previous) tokens.insert(tokens.begin(), kNgramSeparatorToken);
          if (tokens.size() > max_tokens - total) { truncated = true; break; }
          total += tokens.size(); chunks.push_back(std::move(tokens)); previous = true;
        }
      } else return {false, "", "Either file_path or documents must be provided."};
      req.file_path.reset(); req.documents.reset(); req.token_chunks = std::move(chunks);
      // Each control type is serialized in FIFO order. Reuse the shared
      // sequencer; file/document preparation precedes it.
      IntakeTurn turn(corpus_add_order_, corpus_add_order_.issue()); turn.wait();
      auto response = processes_->external_corpus({std::move(req)});
      auto result = std::get<AddExternalCorpusReqOutput>(std::move(response.result));
      if (result.success && truncated) result.message += " (truncated: exceeded " + std::to_string(max_tokens) + " token limit)";
      return result;
    } catch (const std::exception& error) { return {false, "", error.what()}; }
  }
  RemoveExternalCorpusReqOutput remove_external_corpus(std::string id) {
    if (server_args_.speculative_algorithm != "NGRAM")
      return {false, "Ngram speculative decoding is not enabled."};
    IntakeTurn turn(corpus_remove_order_, corpus_remove_order_.issue()); turn.wait();
    auto response = processes_->external_corpus({RemoveExternalCorpusReqInput{std::move(id), ""}});
    return std::get<RemoveExternalCorpusReqOutput>(std::move(response.result));
  }
  ListExternalCorporaReqOutput list_external_corpora() {
    if (server_args_.speculative_algorithm != "NGRAM")
      return {false, {}, "Ngram speculative decoding is not enabled."};
    IntakeTurn turn(corpus_list_order_, corpus_list_order_.issue()); turn.wait();
    auto response = processes_->external_corpus({ListExternalCorporaReqInput{}});
    return std::get<ListExternalCorporaReqOutput>(std::move(response.result));
  }
  // HiCache storage attach/detach/clear: one queued call per control type,
  // applied by every rank at the same step.
  HiCacheStorageReqOutput hicache_storage(HiCacheStorageReqInput req) {
    IntakeTurn turn(hicache_storage_order_, hicache_storage_order_.issue()); turn.wait();
    try { return processes_->hicache_storage(std::move(req)); }
    catch (const std::exception& error) { return {"", false, error.what()}; }
  }

  bool healthy() const noexcept {
    return !failed_.load(std::memory_order_acquire) && !processes_->shutting_down();
  }

  std::string failure_reason() const {
    std::lock_guard<std::mutex> lock(failure_mutex_);
    return failure_;
  }

  // A one-token greedy request on input [0]; the server is healthy once any
  // output arrives after the check started (polled each second, up to
  // `timeout`). The probe is then dropped.
  bool generation_healthy(std::chrono::milliseconds timeout) {
    if (!healthy())
      return false;
    std::unique_lock<std::mutex> probe_lock(probe_mutex_, std::try_to_lock);
    if (!probe_lock.owns_lock())
      return false;
    if (!stale_probe_.empty()) {
      requests_.remove(stale_probe_);
      stale_probe_.clear();
    }
    const auto tic = std::chrono::steady_clock::now();
    GenerationRequest probe;
    probe.request_id = "HEALTH_CHECK_" + std::to_string(::getpid()) + "_" +
                       std::to_string(next_request_id_.fetch_add(1));
    probe.prompt_token_ids = {0};
    probe.max_new_tokens = 1;
    probe.sampling.temperature = 0.0F;
    const RequestId id = submit(std::move(probe));
    const auto deadline = tic + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      if (last_receive_.load(std::memory_order_acquire) > tic.time_since_epoch().count()) {
        (void)abort(id);
        (void)requests_.wait(id);
        return healthy();
      }
    }
    // The scheduler may be wedged: do not wait for the probe; the next check
    // forgets it.
    (void)abort(id);
    stale_probe_ = id;
    return false;
  }

private:
  void dispatch_output(ipc::BatchTokenIDOutput output) {
    for (std::size_t row = 0; row < output.request_ids.size(); ++row) {
      RequestManager::Output out;
      out.request_id = output.request_ids[row];
      out.token_ids = output.output_token_ids[row];
      out.logprobs.reserve(output.output_logprobs[row].size());
      for (const auto &entry : output.output_logprobs[row]) {
        GenerationEvent::TokenLogprob converted;
        converted.token_id = entry.token_id;
        converted.logprob = static_cast<float>(entry.logprob);
        for (std::size_t index = 0; index < entry.top_token_ids.size(); ++index)
          converted.top_logprobs.emplace_back(
              entry.top_token_ids[index],
              static_cast<float>(entry.top_logprobs[index]));
        out.logprobs.push_back(std::move(converted));
      }
      if (!output.input_logprobs.empty() && !output.input_logprobs[row].empty()) {
        std::vector<GenerationEvent::InputTokenLogprob> input;
        input.reserve(output.input_logprobs[row].size());
        for (const auto &entry : output.input_logprobs[row]) {
          GenerationEvent::InputTokenLogprob converted;
          converted.token_id = entry.token_id;
          if (entry.logprob)
            converted.logprob = static_cast<float>(*entry.logprob);
          for (std::size_t index = 0; index < entry.top_token_ids.size(); ++index)
            converted.top_logprobs.emplace_back(
                entry.top_token_ids[index], static_cast<float>(entry.top_logprobs[index]));
          input.push_back(std::move(converted));
        }
        out.input_logprobs = std::move(input);
      }
      if (output.finish_reasons[row])
        out.finish_reason = translate_finish_reason(*output.finish_reasons[row]);
      out.scheduler_epoch = output.plan_epoch;
      out.plan_digest = output.plan_digest;
      const std::optional<GenerationFinishReason> finish = out.finish_reason;
      requests_.apply(std::move(out), [&](GenerationResult &result) {
        result.dp_rank = output.dp_rank;
        result.queue_seconds = output.metrics[row].queue_seconds;
        result.prefill_seconds = output.metrics[row].prefill_seconds;
        result.decode_seconds = output.metrics[row].decode_seconds;
        result.ttft_seconds = output.metrics[row].ttft_seconds;
        result.makespan_seconds = output.metrics[row].makespan_seconds;
        result.inter_token_latency_seconds =
            output.metrics[row].completion_tokens > 1
                ? output.metrics[row].decode_seconds /
                      static_cast<double>(output.metrics[row].completion_tokens -
                                          1)
                : 0.0;
        result.retraction_count = output.metrics[row].retraction_count;
        result.spec_verify_ct = output.metrics[row].spec_verify_ct;
        result.spec_num_correct_drafts = output.metrics[row].spec_num_correct_drafts;
        result.spec_num_proposed_drafts = output.metrics[row].spec_num_proposed_drafts;
        result.spec_correct_drafts_histogram =
            output.metrics[row].spec_correct_drafts_histogram;
        result.request_slot = output.metrics[row].request_slot;
        result.request_generation = output.metrics[row].request_generation;
        result.mamba_state_slot = output.metrics[row].recurrent_state_slot;
        result.radix_prefix_tokens =
            static_cast<std::int64_t>(output.metrics[row].cached_tokens);
        result.cached_tokens_device = output.metrics[row].cached_tokens_device;
        result.cached_tokens_host = output.metrics[row].cached_tokens_host;
        result.cached_tokens_storage = output.metrics[row].cached_tokens_storage;
        result.storage_backend = output.metrics[row].storage_backend;
        result.radix_cached_tokens =
            output.runtime_metrics.radix_cached_tokens;
        result.radix_cache_hit = output.metrics[row].cached_tokens != 0;
        result.radix_snapshot_count =
            output.runtime_metrics.radix_snapshot_count;
        result.radix_splits = output.runtime_metrics.radix_splits;
        result.radix_evictions = output.runtime_metrics.radix_evictions;
        result.radix_lock_count_after =
            output.runtime_metrics.radix_lock_count;
        result.radix_locks_cleared =
            output.runtime_metrics.radix_locks_cleared;
        result.max_batch_size = output.runtime_metrics.max_batch_size;
        result.mixed_batch_size = output.runtime_metrics.mixed_batch_size;
        result.batch_size_histogram =
            output.runtime_metrics.batch_size_histogram;
        result.timed_decode_tokens =
            output.runtime_metrics.timed_decode_tokens;
        result.decode_tokens_batch_ge_2 =
            output.runtime_metrics.decode_tokens_batch_ge_2;
        result.prefill_forward_calls =
            output.runtime_metrics.prefill_forward_calls;
        result.prefill_rows = output.runtime_metrics.prefill_rows;
        result.prefill_input_tokens =
            output.runtime_metrics.prefill_input_tokens;
        result.prefill_rows_in_packed_calls =
            output.runtime_metrics.prefill_rows_in_packed_calls;
        result.max_prefill_batch_size =
            output.runtime_metrics.max_prefill_batch_size;
        result.mixed_epochs = output.runtime_metrics.mixed_epochs;
        result.mixed_prefill_rows =
            output.runtime_metrics.mixed_prefill_rows;
        result.mixed_decode_rows = output.runtime_metrics.mixed_decode_rows;
        result.preemption_count = output.runtime_metrics.preemption_count;
        result.prefix_cache_hit_count =
            output.runtime_metrics.prefix_cache_hits;
        result.request_slots_high_watermark =
            output.runtime_metrics.request_slots_high_watermark;
        result.kv_pages_high_watermark =
            output.runtime_metrics.kv_pages_high_watermark;
        result.kv_tokens_high_watermark =
            output.runtime_metrics.kv_tokens_high_watermark;
        result.recurrent_slots_high_watermark =
            output.runtime_metrics.recurrent_slots_high_watermark;
        result.radix_locks_high_watermark =
            output.runtime_metrics.radix_locks_high_watermark;
        result.radix_snapshots_high_watermark =
            output.runtime_metrics.radix_snapshots_high_watermark;
        result.scheduler_epochs = output.runtime_metrics.scheduler_epochs;
        result.scheduler_zero_mq = true;
        result.plan_consensus = true;
        result.result_consensus = true;
        result.last_plan_digest = output.plan_digest;
        result.last_result_digest = output.result_digest;
        result.cuda_graph_used =
            result.cuda_graph_used ||
            output.runtime_metrics.cuda_graph_used_this_epoch;
        result.cuda_graph_used_this_epoch =
            output.runtime_metrics.cuda_graph_used_this_epoch;
        result.cuda_graph_captured_this_epoch =
            output.runtime_metrics.cuda_graph_captured_this_epoch;
        result.cuda_graph_nodes = output.runtime_metrics.cuda_graph_nodes;
        result.cuda_graph_capture_count =
            output.runtime_metrics.cuda_graph_capture_count;
        result.cuda_graph_replay_count =
            output.runtime_metrics.cuda_graph_replay_count;
        result.concurrent_batch_cuda_graph_used =
            result.concurrent_batch_cuda_graph_used ||
            output.runtime_metrics.concurrent_batch_cuda_graph_used;
        result.flashinfer_allreduce_enabled =
            output.runtime_metrics.flashinfer_allreduce_enabled;
        result.flashinfer_allreduce_calls =
            output.runtime_metrics.flashinfer_allreduce_calls;
        result.request_pool_capacity =
            output.runtime_metrics.request_pool_capacity;
        result.request_pool_available_after =
            output.runtime_metrics.request_pool_available;
        result.request_mapping_entries_after =
            output.runtime_metrics.request_mapping_entries;
        result.request_mapping_cleared =
            output.runtime_metrics.request_mapping_cleared;
        result.kv_page_size = output.runtime_metrics.kv_page_size;
        result.kv_page_count = output.runtime_metrics.kv_page_count;
        result.kv_available_pages_after =
            output.runtime_metrics.kv_available_pages;
        result.kv_page_table_entries_after =
            output.runtime_metrics.kv_page_table_entries;
        result.kv_page_table_cleared =
            output.runtime_metrics.kv_page_table_cleared;
        result.mamba_state_capacity =
            output.runtime_metrics.mamba_state_capacity;
        result.mamba_state_available_after =
            output.runtime_metrics.mamba_state_available;
        result.mamba_state_cleared =
            output.runtime_metrics.mamba_state_cleared;
        if (finish)
          result.stopped_on_eos = finish->kind == GenerationFinishReasonKind::Stop &&
                                  !finish->matched_str;
      });
    }
  }

public:
  std::shared_ptr<IngressActivity> ingress_activity() const { return processes_->ingress_activity(); }
  std::vector<LoadSnapshot> get_loads() const {
    const auto start = TokenizerMetricsCollector::monotonic_seconds();
    auto result = processes_->get_loads();
    if (metrics_) metrics_->observe_get_loads(TokenizerMetricsCollector::monotonic_seconds() - start);
    return result;
  }
  std::string prometheus_metrics() const {
    if (!metrics_) return {};
    for (const auto& load : processes_->get_loads()) scheduler_metrics_->log_stats(load);
    return metrics_->render() + scheduler_metrics_->render();
  }
private:

  GenerationConfig generation_config_;
  bool radix_cache_ = true;
  std::string request_id_prefix_;
  GenerationResult initial_result_;
  std::unique_ptr<TokenizerMetricsCollector> metrics_;
  std::unique_ptr<SchedulerMetricsCollector> scheduler_metrics_;
  RequestManager requests_;
  std::unique_ptr<Tokenizer> tokenizer_;
  mutable std::mutex tokenizer_mutex_;
  IntakeSequencer corpus_add_order_, corpus_remove_order_, corpus_list_order_;
  IntakeSequencer hicache_storage_order_;
  std::atomic<std::uint64_t> next_request_id_{1};
  // Last: the scheduler processes call back into requests_ until they stop.
  std::unique_ptr<SchedulerProcessGroup> processes_;
};

SchedulerEngine::SchedulerEngine(Options options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}
SchedulerEngine::~SchedulerEngine() = default;
std::vector<LoadSnapshot> SchedulerEngine::get_loads() const { return impl_->get_loads(); }
std::shared_ptr<IngressActivity> SchedulerEngine::ingress_activity() const {
  return impl_->ingress_activity();
}
std::string SchedulerEngine::prometheus_metrics() const { return impl_->prometheus_metrics(); }
RequestId SchedulerEngine::submit(GenerationRequest request) {
  return impl_->submit(std::move(request));
}
std::vector<RequestId> SchedulerEngine::submit_batch(std::vector<GenerationRequest> requests) {
  return impl_->submit_batch(std::move(requests));
}
bool SchedulerEngine::abort(std::string_view request_id) { return impl_->abort(request_id); }
void SchedulerEngine::abort_request(std::string_view rid, bool abort_all) {
  impl_->abort_request(rid, abort_all);
}
std::optional<GenerationEvent> SchedulerEngine::wait_event(std::chrono::milliseconds timeout) {
  return impl_->wait_event(timeout);
}
GenerationResult SchedulerEngine::wait(std::string_view request_id) {
  return impl_->wait(request_id);
}
std::vector<std::uint32_t> SchedulerEngine::encode(std::string_view prompt) const {
  return impl_->encode(prompt);
}
std::size_t SchedulerEngine::worker_count() const noexcept { return impl_->worker_count(); }
std::vector<std::int64_t> SchedulerEngine::process_ids() const { return impl_->process_ids(); }
bool SchedulerEngine::supports_input_logprobs() const noexcept {
  return impl_->supports_input_logprobs();
}
void SchedulerEngine::publish_resolved_server_args(ServerArgs& args) const {
  impl_->publish_resolved_server_args(args);
}
FlushCacheResult SchedulerEngine::flush_cache(double timeout_s) {
  return impl_->flush_cache(timeout_s);
}
AddExternalCorpusReqOutput SchedulerEngine::add_external_corpus(AddExternalCorpusReqInput req) { return impl_->add_external_corpus(std::move(req)); }
RemoveExternalCorpusReqOutput SchedulerEngine::remove_external_corpus(std::string id) { return impl_->remove_external_corpus(std::move(id)); }
ListExternalCorporaReqOutput SchedulerEngine::list_external_corpora() { return impl_->list_external_corpora(); }
AddExternalCorpusReqOutput SchedulerEngineRuntime::add_external_corpus(AddExternalCorpusReqInput req) { return engine_.add_external_corpus(std::move(req)); }
RemoveExternalCorpusReqOutput SchedulerEngineRuntime::remove_external_corpus(std::string id) { return engine_.remove_external_corpus(std::move(id)); }
HiCacheStorageReqOutput SchedulerEngine::hicache_storage(HiCacheStorageReqInput req) { return impl_->hicache_storage(std::move(req)); }
HiCacheStorageReqOutput SchedulerEngineRuntime::hicache_storage(HiCacheStorageReqInput req) { return engine_.hicache_storage(std::move(req)); }
ListExternalCorporaReqOutput SchedulerEngineRuntime::list_external_corpora() { return engine_.list_external_corpora(); }
bool SchedulerEngine::healthy() const noexcept { return impl_->healthy(); }
std::string SchedulerEngine::failure_reason() const { return impl_->failure_reason(); }
bool SchedulerEngine::generation_healthy(std::chrono::milliseconds timeout) {
  return impl_->generation_healthy(timeout);
}

SchedulerEngineRuntime::SchedulerEngineRuntime(SchedulerEngine::Options options)
    : engine_(std::move(options)) {}

GenerationResult SchedulerEngineRuntime::generate(std::string_view prompt,
                                                  std::uint32_t max_new_tokens,
                                                  SamplingParameters sampling) {
  GenerationRequest request;
  request.prompt_token_ids = engine_.encode(prompt);
  request.max_new_tokens = max_new_tokens;
  request.sampling = std::move(sampling);
  return engine_.wait(engine_.submit(std::move(request)));
}
RequestId SchedulerEngineRuntime::submit_token_ids(GenerationRequest request) {
  return engine_.submit(std::move(request));
}
std::vector<RequestId>
SchedulerEngineRuntime::submit_token_ids_batch(std::vector<GenerationRequest> requests) {
  return engine_.submit_batch(std::move(requests));
}
bool SchedulerEngineRuntime::cancel(std::string_view request_id) {
  return engine_.abort(request_id);
}
void SchedulerEngineRuntime::abort_request(std::string_view rid, bool abort_all) {
  engine_.abort_request(rid, abort_all);
}
std::optional<GenerationEvent>
SchedulerEngineRuntime::wait_event(std::chrono::milliseconds timeout) {
  return engine_.wait_event(timeout);
}
GenerationResult SchedulerEngineRuntime::wait(std::string_view request_id) {
  return engine_.wait(request_id);
}
std::vector<GenerationResult>
SchedulerEngineRuntime::generate_batch(std::vector<GenerationRequest> requests) {
  const std::vector<RequestId> ids = engine_.submit_batch(std::move(requests));
  std::vector<GenerationResult> results;
  results.reserve(ids.size());
  for (const RequestId &id : ids)
    results.push_back(engine_.wait(id));
  return results;
}
bool SchedulerEngineRuntime::supports_input_logprobs() const noexcept {
  return engine_.supports_input_logprobs();
}
void SchedulerEngineRuntime::publish_resolved_server_args(ServerArgs& args) const {
  engine_.publish_resolved_server_args(args);
}
std::optional<FlushCacheResult> SchedulerEngineRuntime::flush_cache(double timeout_s) {
  return engine_.flush_cache(timeout_s);
}
bool SchedulerEngineRuntime::healthy() const noexcept { return engine_.healthy(); }
std::string SchedulerEngineRuntime::failure_reason() const { return engine_.failure_reason(); }
bool SchedulerEngineRuntime::generation_healthy(std::chrono::milliseconds timeout) {
  return engine_.generation_healthy(timeout);
}

}  // namespace qvac_grid
