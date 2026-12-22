#include "qvac_grid/observability/memory_trace.h"
#include "qvac_grid/layers/engram_history.h"
#include "qvac_grid/distributed/cpu_group.h"
#include "qvac_grid/speculative/external_corpus_manager.h"
#include "qvac_grid/speculative/ngram_generation.h"
#include "qvac_grid/model_executor/decode_graph_schedule.h"
#include "qvac_grid/managers/scheduler_components/memory_usage.h"
#include "qvac_grid/constrained/grammar_manager.h"
#include "qvac_grid/managers/scheduler_loop.h"
#include "qvac_grid/utils/trace.h"
#include "qvac_grid/managers/scheduler_components/dp_attn.h"
#include "qvac_grid/mem_cache/mamba_radix_cache_strategy.h"
#include "qvac_grid/managers/scheduler_load_inquirer.h"
#include "qvac_grid/managers/scheduler_components/metrics_reporter.h"
#include "qvac_grid/managers/scheduler_components/step_counters.h"
#include "qvac_grid/observability/cuda_device_timer.h"
#include <cuda_runtime_api.h>

#include <ATen/Functions.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>

#include <unistd.h>

#include "qvac_grid/managers/finish_state.h"
#include "qvac_grid/managers/request_length.h"
#include "qvac_grid/sampling/grammar_accept.h"
#include "qvac_grid/model_executor/constrained_decoding.h"
#include "qvac_grid/mem_cache/hybrid_prefix_cache.h"
#include "qvac_grid/mem_cache/hicache_attachment.h"
#include "qvac_grid/mem_cache/host_allocator.h"
#include "qvac_grid/mem_cache/host_memory.h"
#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/model_executor/memory_defaults.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include "qvac_grid/distributed/rank_consensus_checker.h"

namespace qvac_grid {
SpeculativeRequestView speculative_request_view(const Req& req,
    std::int64_t slot, std::size_t inflight_steps) {
  return {req.rid,
      req.mm_inputs ? req.mm_inputs->input_ids : req.origin_input_ids,
      req.output_ids, inflight_steps, slot};
}
namespace {

using Clock = std::chrono::steady_clock;

void trace_batch_phase(const char* phase, std::uint64_t epoch,
                       const ScheduleBatch& batch, int rank) {
  if (rank != 0 || std::getenv("QVAC_GRID_SCHEDULER_TRACE") == nullptr) return;
  std::ostringstream line;
  line << "scheduler_batch phase=" << phase << " epoch=" << epoch
       << " time_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(
              Clock::now().time_since_epoch()).count()
       << " prefill_rows=" << batch.num_prefill_reqs;
  for (const auto& req : batch.reqs) line << " [" << req->rid << "]";
  line << '\n';
  write_trace(line.str());
}

void trace_prefill_delayer(const PrefillDelayer::Output& released, std::uint64_t epoch,
                           int rank) {
  if (rank != 0 || std::getenv("QVAC_GRID_SCHEDULER_TRACE") == nullptr) return;
  std::ostringstream line;
  line << "prefill_delayer phase=released epoch=" << epoch
       << " reason=" << (released.reason == PrefillDelayer::Reason::kWaitTimeout ? "wait_timeout"
              : released.reason == PrefillDelayer::Reason::kTokenWatermark ? "token_watermark"
              : "wait_success")
       << " passes=" << released.wait_forward_passes
       << " seconds=" << released.wait_seconds
       << " prefillable=" << released.num_prefillable << '\n';
  write_trace(line.str());
}

void trace_terminal_overlap(std::string_view action, std::string_view mode,
                            std::uint64_t epoch) {
  write_trace("terminal_overlap_" + std::string(action) + " " + std::string(mode) +
              " epoch=" + std::to_string(epoch) + "\n");
}

std::vector<std::uint32_t> logical_tokens(const Req &req) {
  std::vector<std::uint32_t> result;
  result.reserve(req.origin_input_ids.size() + req.output_ids.size());
  const auto append = [&](SchedulerTokenId token) {
    if (token < 0 || token > static_cast<SchedulerTokenId>(
                                 std::numeric_limits<std::uint32_t>::max())) {
      throw std::out_of_range("scheduler token ID is outside uint32 range");
    }
    result.push_back(static_cast<std::uint32_t>(token));
  };
  const auto& origin=req.mm_inputs ? req.mm_inputs->input_ids : req.origin_input_ids;
  for (const SchedulerTokenId token : origin)
    append(token);
  for (const SchedulerTokenId token : req.output_ids)
    append(token);
  return result;
}

const BatchRowView &
require_view(std::span<const BatchRowView> views,
             std::string_view rid) {
  const auto found = std::find_if(
      views.begin(), views.end(),
      [&](const BatchRowView &view) { return view.rid == rid; });
  if (found == views.end()) {
    throw std::invalid_argument("missing runtime view for request " +
                                std::string(rid));
  }
  if (found->slot <= 0) {
    throw std::invalid_argument(
        "active requests must use a non-padding request slot");
  }
  return *found;
}

std::int32_t checked_i32(std::int64_t value, std::string_view field) {
  if (value < std::numeric_limits<std::int32_t>::min() ||
      value > std::numeric_limits<std::int32_t>::max()) {
    throw std::overflow_error(std::string(field) + " exceeds int32");
  }
  return static_cast<std::int32_t>(value);
}



class StableDigest final {
public:
  void text(std::string_view value) {
    integer(value.size());
    for (const unsigned char byte : value)
      mix(byte);
  }

  template <typename Integer> void integer(Integer value) {
    using Unsigned = std::make_unsigned_t<Integer>;
    Unsigned bits = static_cast<Unsigned>(value);
    for (std::size_t index = 0; index < sizeof(bits); ++index) {
      mix(static_cast<unsigned char>(bits & 0xffU));
      bits >>= 8U;
    }
  }

  std::string finish() const {
    std::ostringstream output;
    output << "plan-fnv1a64:" << std::hex << std::setfill('0') << std::setw(16)
           << state_;
    return output.str();
  }

private:
  void mix(unsigned char byte) {
    state_ ^= byte;
    state_ *= 1099511628211ULL;
  }

  std::uint64_t state_ = 14695981039346656037ULL;
};

scheduler_ipc::FinishReason
translate_finish_reason(const FinishReason &reason,
                        const std::vector<SchedulerTokenId> &emitted) {
  scheduler_ipc::FinishReason result;
  switch (reason.kind) {
  case FinishReason::Kind::kStop:
    result.kind = scheduler_ipc::FinishReasonKind::Stop;
    // FINISH_MATCHED_STR carries the string, FINISH_MATCHED_TOKEN the token.
    if (reason.matched_str) {
      result.matched_str = reason.matched_str;
    } else if (!emitted.empty()) {
      result.matched_token_id = static_cast<std::uint32_t>(emitted.back());
    }
    break;
  case FinishReason::Kind::kLength:
    result.kind = scheduler_ipc::FinishReasonKind::Length;
    break;
  case FinishReason::Kind::kAbort:
    result.kind = scheduler_ipc::FinishReasonKind::Abort;
    break;
  case FinishReason::Kind::kResourceExhausted:
  case FinishReason::Kind::kError:
    result.kind = scheduler_ipc::FinishReasonKind::Error;
    break;
  }
  result.message = reason.message;
  result.status_code = reason.status_code;
  result.err_type = reason.err_type;
  return result;
}

bool is_resource_failure(std::string_view message) {
  return message.find("out of memory") != std::string_view::npos ||
         message.find("exhausted") != std::string_view::npos ||
         message.find("cannot fit") != std::string_view::npos;
}

} // namespace

void invoke_plan_ready(const PlanReady &plan_ready,
                                  std::uint64_t epoch,
                                  std::string_view plan_digest,
                                  const std::function<void()> &cleanup) {
  if (!plan_ready)
    return;
  try {
    plan_ready(epoch, plan_digest);
  } catch (...) {
    const std::exception_ptr original = std::current_exception();
    try {
      if (cleanup)
        cleanup();
    } catch (...) {
      // Consensus failure remains the primary error. The transport supervisor
      // must terminate the process group even if local cleanup also failed.
    }
    std::rethrow_exception(original);
  }
}

ResolvedSamplingParameters resolve_scheduler_ipc_sampling(
    const GenerationConfig &generation_config,
    const scheduler_ipc::SamplingParameters &sampling) {
  scheduler_ipc::validate(sampling);
  SamplingParameters request;
  request.temperature = static_cast<float>(sampling.temperature);
  request.top_k = sampling.top_k;
  request.top_p = static_cast<float>(sampling.top_p);
  request.min_p = static_cast<float>(sampling.min_p);
  request.repetition_penalty = static_cast<float>(sampling.repetition_penalty);
  request.presence_penalty = static_cast<float>(sampling.presence_penalty);
  request.frequency_penalty = static_cast<float>(sampling.frequency_penalty);
  request.stop_token_ids.assign(sampling.stop_token_ids.begin(),
                                sampling.stop_token_ids.end());
  request.stop_strs = sampling.stop_strs;
  request.stop_regex_strs = sampling.stop_regex_strs;
  request.min_new_tokens = sampling.min_new_tokens;
  request.ignore_eos = sampling.ignore_eos;
  request.seed = sampling.seed;
  request.defaults_source = SamplingDefaultsSource::OpenAI;
  request.return_logprobs = sampling.return_logprobs;
  request.top_logprobs = sampling.top_logprobs;
  request.constraint_kind = sampling.constraint_kind;
  request.constraint = sampling.constraint;
  request.require_reasoning = sampling.require_reasoning;
  for (std::size_t index = 0; index < sampling.logit_bias_token_ids.size();
       ++index)
    request.logit_bias.emplace_back(sampling.logit_bias_token_ids[index],
                                    sampling.logit_bias_values[index]);
  ResolvedSamplingParameters resolved = generation_config.resolve(request);
  resolved.stop_str_max_len = sampling.stop_str_max_len;
  return resolved;
}

namespace {

// The reasoning parser's think_end_token as the tokenizer encodes it
// (add_special_tokens=False); empty without a parser. create_grammar_backend
// wraps grammars in a reasoner backend only when these ids are non-empty.
std::vector<std::int32_t> scheduler_think_end_ids(std::string_view reasoning_parser,
                                                  const Tokenizer &tokenizer) {
  if (reasoning_parser.empty())
    return {};
  const std::optional<ReasoningFormatDetector> detector =
      make_reasoning_detector(reasoning_parser, false, false);
  if (!detector)
    throw std::invalid_argument("--reasoning-parser " + std::string(reasoning_parser) +
                                " is not a registered reasoning parser");
  std::vector<std::int32_t> ids;
  for (const std::uint32_t id : tokenizer.encode(detector->think_end_token()))
    ids.push_back(static_cast<std::int32_t>(id));
  if (ids.empty())
    std::cerr << "Reasoning parser think_end_token '" << detector->think_end_token()
              << "' could not be encoded; grammar-gated reasoning is disabled."
              << std::endl;
  return ids;
}

} // namespace

SchedulerConfig make_scheduler_config(std::int64_t page_size,
                                           std::int64_t max_prefill_tokens,
                                           std::size_t max_running_requests,
                                           std::int64_t chunked_prefill_size,
                                           const ScheduleArguments &schedule,
                                           std::optional<std::int64_t> sliding_window_size,
                                           std::int64_t swa_pool_tokens) {
  if (page_size <= 0 || max_prefill_tokens <= 0 || max_running_requests == 0) {
    throw std::invalid_argument("invalid scheduler capacity");
  }
  SchedulerConfig config;
  config.prefill.page_size = page_size;
  config.prefill.sliding_window_size = sliding_window_size;
  config.prefill.swa_pool_tokens = swa_pool_tokens;
  config.prefill.max_prefill_tokens = max_prefill_tokens;
  // PrefillAdder.rem_chunk_tokens; None (no chunking) for -1.
  if (chunked_prefill_size > 0)
    config.prefill.chunked_prefill_size = chunked_prefill_size;
  // Admission has no recurrent-slot term: max_running_requests is capped by the
  // recurrent pool instead.
  // server_args schedule_policy default.
  const std::unordered_map<std::string, SchedulePolicyKind> policies{
      {"fcfs", SchedulePolicyKind::kFcfs}, {"lpm", SchedulePolicyKind::kLongestPrefixMatch},
      {"random", SchedulePolicyKind::kRandom}, {"dfs-weight", SchedulePolicyKind::kDfsWeight},
      {"lof", SchedulePolicyKind::kLongestOutput}, {"routing-key", SchedulePolicyKind::kRoutingKey},
      {"hrrn", SchedulePolicyKind::kHrrn}};
  if (!policies.contains(schedule.schedule_policy))
    throw std::invalid_argument("Unknown schedule_policy: " + schedule.schedule_policy +
        "; priority scheduling uses --enable-priority-scheduling with fcfs or lof");
  config.policy = policies.at(schedule.schedule_policy);
  if (schedule.enable_priority_scheduling && config.policy != SchedulePolicyKind::kFcfs &&
      config.policy != SchedulePolicyKind::kLongestOutput)
    throw std::invalid_argument("--enable-priority-scheduling requires --schedule-policy fcfs or lof");
  config.retraction_policy = schedule.retraction_policy == "priority"
      ? RetractionPolicy::kPriority : RetractionPolicy::kLength;
  if (config.retraction_policy == RetractionPolicy::kPriority && !schedule.enable_priority_scheduling)
    throw std::invalid_argument("--retraction-policy priority requires --enable-priority-scheduling");
  if (schedule.prefill_max_requests)
    config.prefill.max_prefill_requests = *schedule.prefill_max_requests;
  config.prefill_decode_interval = schedule.prefill_decode_interval;
  config.enable_priority_scheduling = schedule.enable_priority_scheduling;
  // Preemption is on with priority scheduling unless
  // --disable-priority-preemption.
  config.enable_priority_preemption = schedule.enable_priority_scheduling &&
                                      !schedule.disable_priority_preemption;
  config.schedule_low_priority_values_first =
      schedule.schedule_low_priority_values_first;
  config.prefill.priority_preemption_threshold =
      schedule.priority_scheduling_preemption_threshold;
  config.prefill.exact_chunk_fill = schedule.exact_chunk_fill;
  // Mixed chunks: --enable-mixed-chunk with chunked prefill on.
  config.enable_mixed_prefill_decode =
      schedule.enable_mixed_chunk && chunked_prefill_size > 0;
  // The initial new-token ratio 0.7 scaled by --schedule-conservativeness, the
  // minimum factor 0.14 and 600 decay steps.
  config.prefill.new_token_ratio =
      std::min(0.7 * schedule.schedule_conservativeness, 1.0);
  config.min_new_token_ratio =
      std::min(config.prefill.new_token_ratio * 0.14, 1.0);
  config.new_token_ratio_decay_steps = 600;
  config.max_running_requests = max_running_requests;
  config.max_queued_requests = schedule.max_queued_requests;
  config.request_waiting_timeout =
      request_timeout_from_environment("SGLANG_REQ_WAITING_TIMEOUT");
  config.request_running_timeout =
      request_timeout_from_environment("SGLANG_REQ_RUNNING_TIMEOUT");
  // Rank 0 of the scheduler processes decides timeouts and broadcasts them
  // (SchedulerLoop::poll_timeout_aborts).
  config.abort_timeouts_in_scheduler = false;
  return config;
}

// A row's extend logprob start, shared with the prefill candidate vote, which
// happens before rank-local KV locations are allocated.
static std::int64_t prefill_logprob_start(const Req& req, std::int64_t prefix,
    std::int64_t length, std::int64_t requested_start) {
  if (requested_start >= 0) return std::clamp(requested_start - prefix, std::int64_t{0}, length);
  const auto prompt_size = req.mm_inputs ? req.mm_inputs->input_ids.size() : req.origin_input_ids.size();
  return std::min(static_cast<std::int64_t>(prompt_size + req.output_ids.size()) - prefix, length);
}

ScheduleBatch prepare_forward_inputs(
    const ScheduleBatch &batch,
    std::span<const BatchRowView> runtime_views, std::int64_t vocab_size) {
  ScheduleBatch result = batch;
  result.forward_mode = batch.forward_mode;
  result.num_prefill_reqs = static_cast<std::int64_t>(batch.num_prefill_reqs);
  if (batch.forward_mode == ForwardMode::IDLE)
    return result;
  if (batch.reqs.empty()) {
    throw std::invalid_argument("non-idle scheduler batch is empty");
  }
  const bool extend = batch.forward_mode != ForwardMode::DECODE;
  if (extend && (batch.prefix_lens.size() != batch.reqs.size() ||
                 batch.extend_lens.size() != batch.reqs.size())) {
    throw std::invalid_argument("scheduler extend metadata is incomplete");
  }

  std::vector<std::int32_t> extend_lens;
  std::vector<std::int32_t> prefix_lens;
  std::int64_t total_tokens = 0;
  result.orig_seq_lens.emplace();
  result.positions.emplace();
  for (std::size_t row = 0; row < batch.reqs.size(); ++row) {
    const ReqPtr &req = batch.reqs[row];
    if (!req)
      throw std::invalid_argument("scheduler batch contains null req");
    const BatchRowView &runtime = require_view(runtime_views, req->rid);
    std::vector<SchedulerTokenId> logical=req->origin_input_ids;
    logical.insert(logical.end(),req->output_ids.begin(),req->output_ids.end());

    std::int64_t begin = 0;
    std::int64_t end = 0;
    if (extend) {
      begin = batch.prefix_lens[row];
      end = begin + batch.extend_lens[row];
      if (begin < 0 || end <= begin ||
          end > static_cast<std::int64_t>(logical.size())) {
        throw std::invalid_argument("invalid scheduler extend range");
      }
      prefix_lens.push_back(checked_i32(begin, "extend prefix"));
      extend_lens.push_back(checked_i32(end - begin, "extend length"));
    } else {
      begin = req->kv.kv_committed_len;
      end = begin + 1;
      if (req->output_ids.empty() ||
          begin != static_cast<std::int64_t>(logical.size()) - 1) {
        throw std::invalid_argument("decode must consume output_ids.back()");
      }
    }
    if (end > static_cast<std::int64_t>(runtime.token_locations.size())) {
      throw std::invalid_argument(
          "runtime token locations do not cover scheduler target for " + req->rid +
          ": target=" + std::to_string(end) +
          " locations=" + std::to_string(runtime.token_locations.size()));
    }

    result.req_pool_indices.push_back(runtime.slot);
    result.seq_lens.push_back(end);
    result.orig_seq_lens->push_back(
        checked_i32(req->kv.kv_committed_len, "original sequence length"));
    for (std::int64_t token = begin; token < end; ++token) {
      result.input_ids.push_back(logical[static_cast<std::size_t>(token)]);
      result.out_cache_loc.push_back(
          runtime.token_locations[static_cast<std::size_t>(token)]);
      result.positions->push_back(token);
      ++total_tokens;
    }
  }

  result.seq_lens_sum = std::accumulate(result.seq_lens.begin(),
                                        result.seq_lens.end(), std::int64_t{0});
  if (extend) {
    // Extend preparation with return_logprob: each row's logprob start
    // (prefill_logprob_start) and the prompt tokens its logprob rows predict,
    // padded with 0 past the prompt and clamped to the vocabulary. Decode rows
    // of a mixed batch compute no logprob row.
    const bool return_logprob =
        std::any_of(batch.reqs.begin(), batch.reqs.end(), [&](const ReqPtr &req) {
          return require_view(runtime_views, req->rid).return_logprob;
        });
    if (return_logprob) {
      if (vocab_size <= 0)
        throw std::invalid_argument("logprob rows need the vocabulary size");
      result.return_logprob = true;
      result.extend_logprob_start_lens.emplace();
      result.top_logprobs_nums.emplace();
      result.extend_input_logprob_token_ids.emplace();
      for (std::size_t row = 0; row < batch.reqs.size(); ++row) {
        const ReqPtr &req = batch.reqs[row];
        const BatchRowView &runtime = require_view(runtime_views, req->rid);
        const std::int64_t prefix = prefix_lens[row];
        const std::int64_t extend_len = extend_lens[row];
        const bool prefill = batch.forward_mode == ForwardMode::EXTEND ||
                             row < batch.num_prefill_reqs;
        const std::int64_t logprob_start_len =
            runtime.return_logprob ? runtime.logprob_start_len : -1;
        const auto &origin = req->origin_input_ids;
        const auto origin_len = static_cast<std::int64_t>(origin.size());
        std::int64_t start = extend_len;
        if (prefill) {
          start = prefill_logprob_start(*req, prefix, extend_len, logprob_start_len);
          std::int64_t global_start =
              std::max(prefix, logprob_start_len == -1 ? origin_len : logprob_start_len);
          const std::int64_t global_end = std::min(prefix + extend_len + 1, origin_len);
          std::int64_t written = 0;
          for (std::int64_t i = global_start + 1; i < global_end; ++i, ++written)
            result.extend_input_logprob_token_ids->push_back(std::clamp<std::int64_t>(
                origin[static_cast<std::size_t>(i)], 0, vocab_size - 1));
          for (; written < extend_len - start; ++written)
            result.extend_input_logprob_token_ids->push_back(0);
        }
        result.extend_logprob_start_lens->push_back(checked_i32(start, "logprob start"));
        result.top_logprobs_nums->push_back(runtime.return_logprob ? runtime.top_logprobs_num
                                                                   : 0);
      }
    }
    result.extend_seq_lens = std::move(extend_lens);
    result.extend_prefix_lens = std::move(prefix_lens);
    result.extend_num_tokens = total_tokens;
  }
  // ScheduleBatch.is_prefill_only: every request is prefill-only
  // (max_new_tokens 0); a mixed or decode batch never is.
  result.is_prefill_only =
      batch.forward_mode == ForwardMode::EXTEND &&
      std::all_of(batch.reqs.begin(), batch.reqs.end(),
                  [](const ReqPtr &req) { return req->max_new_tokens == 0; });
  result.is_extend_in_batch =
      batch.forward_mode == ForwardMode::MIXED;
  // The scheduler-driven decode path deliberately does not opt into graphs.
  result.can_run_decode_cuda_graph = false;
  return result;
}

std::vector<ScheduleBatch>
model_execution_batches(const ScheduleBatch &batch) {
  if (batch.empty())
    return {};
  if (batch.forward_mode == ForwardMode::MIXED &&
      (batch.num_prefill_reqs == 0 ||
       batch.num_prefill_reqs >= batch.reqs.size() ||
       batch.prefix_lens.size() != batch.reqs.size() ||
       batch.extend_lens.size() != batch.reqs.size())) {
    throw std::invalid_argument("mixed scheduler batch boundary is invalid");
  }
  return {batch};
}

DecodeGraphPlan
decode_graph_plan(bool graph_enabled,
                       const DecodeGraphState &graph_state,
                       const ScheduleBatch &batch,
                       std::span<const BatchRowView> runtime_views) {
  DecodeGraphPlan result;
  result.graph_generation = graph_state.generation;
  result.captured_graphs = graph_state.captured_graphs;
  result.raw_batch_size = static_cast<std::int64_t>(batch.reqs.size());
  if (!graph_enabled || batch.forward_mode != ForwardMode::DECODE ||
      batch.reqs.empty() || batch.num_prefill_reqs != 0 ||
      runtime_views.size() != batch.reqs.size()) {
    return result;
  }
  for (std::size_t row = 0; row < batch.reqs.size(); ++row) {
    if (!batch.reqs[row] || runtime_views[row].rid != batch.reqs[row]->rid) {
      return result;
    }
    const BatchRowView &runtime = runtime_views[row];
    // Slot zero is padding. A negative recurrent slot means that the model
    // has no recurrent pool; it must not exclude an otherwise valid target
    // decode graph (DeepSeek is FULL+SWA, not FULL+MAMBA).
    if (runtime.slot <= 0 || runtime.recurrent_state_slot == 0 ||
        !runtime.normal_target_decode) {
      return result;
    }
  }
  const auto bucket = std::lower_bound(
      graph_state.batch_sizes.begin(), graph_state.batch_sizes.end(),
      static_cast<std::int64_t>(batch.reqs.size()));
  if (bucket == graph_state.batch_sizes.end() || *bucket <= 0)
    return result;
  result.graph_key = {ForwardMode::DECODE, 1, *bucket};
  result.graph_captured =
      std::find(graph_state.captured_graphs.begin(),
                graph_state.captured_graphs.end(),
                result.graph_key) != graph_state.captured_graphs.end();
  result.execution_kind = result.graph_captured
                              ? DecodeGraphExecutionKind::Replay
                              : DecodeGraphExecutionKind::Capture;
  if (batch.reqs.size() == 1) {
    result.recurrent_state_slot = runtime_views.front().recurrent_state_slot;
  }
  return result;
}

DecodeGraphPlan single_request_decode_graph_plan(
    bool graph_enabled, std::uint64_t graph_generation, bool graph_captured,
    const ScheduleBatch &batch,
    std::span<const BatchRowView> runtime_views) {
  DecodeGraphState state;
  state.generation = graph_generation;
  state.batch_sizes = {1};
  if (graph_captured)
    state.captured_graphs.push_back({ForwardMode::DECODE, 1, 1});
  return decode_graph_plan(graph_enabled, state, batch, runtime_views);
}

std::string
batch_plan_digest(std::uint64_t epoch,
                       const std::optional<ScheduleBatch> &batch,
                       std::span<const BatchRowView> runtime_views,
                       DecodeGraphPlan graph_plan) {
  StableDigest digest;
  digest.text("sgl-batch-plan-v7");
  digest.integer(epoch);
  const ForwardMode mode =
      batch ? batch->forward_mode : ForwardMode::IDLE;
  digest.integer(static_cast<std::uint32_t>(mode));
  digest.integer(batch ? batch->reqs.size() : std::size_t{0});
  digest.integer(batch ? batch->num_prefill_reqs : std::size_t{0});
  digest.integer(static_cast<std::uint32_t>(graph_plan.execution_kind));
  digest.integer(graph_plan.recurrent_state_slot);
  digest.integer(graph_plan.raw_batch_size);
  digest.integer(static_cast<std::int32_t>(graph_plan.graph_key.forward_mode));
  digest.integer(graph_plan.graph_key.token_width);
  digest.integer(graph_plan.graph_key.batch_size);
  digest.integer(graph_plan.graph_generation);
  digest.integer(graph_plan.graph_captured ? 1U : 0U);
  digest.integer(graph_plan.captured_graphs.size());
  for (const DecodeGraphKey &key : graph_plan.captured_graphs) {
    digest.integer(static_cast<std::int32_t>(key.forward_mode));
    digest.integer(key.token_width);
    digest.integer(key.batch_size);
  }
  if (batch) {
    const bool extend = mode != ForwardMode::DECODE;
    if (batch->hicache_consumer_index >= 0) {
      digest.text("hicache_consumer_index");
      digest.integer(batch->hicache_consumer_index);
    }
    for (std::size_t row = 0; row < batch->reqs.size(); ++row) {
      const ReqPtr &req = batch->reqs[row];
      if (!req)
        throw std::invalid_argument("cannot digest a null request");
      // The forwarded range is hashed straight from the prompt and output
      // tokens (logical_tokens' order) without materializing the sequence.
      const auto &origin =
          req->mm_inputs ? req->mm_inputs->input_ids : req->origin_input_ids;
      const auto logical_size = static_cast<std::int64_t>(
          origin.size() + req->output_ids.size());
      const auto runtime =
          std::find_if(runtime_views.begin(), runtime_views.end(),
                       [&](const BatchRowView &view) {
                         return view.rid == req->rid;
                       });
      if (runtime == runtime_views.end()) {
        throw std::invalid_argument("missing runtime digest view");
      }
      const std::int64_t begin =
          extend ? batch->prefix_lens.at(row) : req->kv.kv_committed_len;
      const std::int64_t end =
          extend ? begin + batch->extend_lens.at(row) : begin + 1;
      const bool future_input = !extend && runtime->input_future_epoch != 0;
      if (begin < 0 || end <= begin ||
          (future_input && (runtime->input_future_epoch >= epoch ||
                            begin != logical_size)) ||
          (!future_input && end > logical_size)) {
        throw std::invalid_argument("cannot digest an invalid forward range");
      }
      digest.text(req->rid);
      digest.integer(begin);
      digest.integer(end - begin);
      digest.integer(end);
      digest.integer(runtime->slot);
      digest.integer(runtime->sampling_seed);
      digest.integer(runtime->cacheable ? 1U : 0U);
      digest.integer(runtime->recurrent_state_slot);
      digest.integer(runtime->greedy ? 1U : 0U);
      digest.integer(runtime->repetition_penalty == 1.0F ? 1U : 0U);
      digest.integer(runtime->normal_target_decode ? 1U : 0U);
      digest.integer(future_input ? 1U : 0U);
      if (future_input) {
        digest.integer(runtime->input_future_epoch);
        digest.integer(runtime->input_future_row);
      } else {
        const auto prompt = static_cast<std::int64_t>(origin.size());
        for (std::int64_t token = begin; token < end; ++token) {
          const SchedulerTokenId value =
              token < prompt
                  ? origin[static_cast<std::size_t>(token)]
                  : req->output_ids[static_cast<std::size_t>(token - prompt)];
          if (value < 0 || value > static_cast<SchedulerTokenId>(
                                       std::numeric_limits<std::uint32_t>::max()))
            throw std::out_of_range("scheduler token ID is outside uint32 range");
          digest.integer(static_cast<std::uint32_t>(value));
        }
      }
      // The prefix cache's placement of the forward range.
      const auto placed = std::min<std::int64_t>(
          end, static_cast<std::int64_t>(runtime->token_locations.size()));
      digest.integer(runtime->token_locations.size());
      for (std::int64_t token = begin; token < placed; ++token)
        digest.integer(runtime->token_locations[static_cast<std::size_t>(token)]);
    }
  }
  return digest.finish();
}

std::string
batch_result_digest(std::uint64_t epoch,
                         const SchedulerOutputBatch &output,
                         std::span<const BatchRowResultState> result_states) {
  StableDigest digest;
  digest.text("sgl-batch-result-v2");
  digest.integer(epoch);
  digest.integer(output.events.size());
  for (const TokenOutputEvent &event : output.events) {
    const auto state = std::find_if(result_states.begin(), result_states.end(),
                                    [&](const BatchRowResultState &item) {
                                      return item.rid == event.rid;
                                    });
    if (state == result_states.end()) {
      throw std::invalid_argument("missing request result-digest state");
    }
    digest.text(event.rid);
    digest.integer(event.token_ids.size());
    for (const SchedulerTokenId token : event.token_ids) {
      digest.integer(token);
    }
    digest.integer(event.finished_reason.has_value() ? 1U : 0U);
    if (event.finished_reason) {
      digest.integer(static_cast<std::uint32_t>(event.finished_reason->kind));
    }
  }
  digest.integer(result_states.size());
  for (const BatchRowResultState &state : result_states) {
    digest.text(state.rid);
    digest.integer(state.kv_committed_len);
  }
  return digest.finish();
}

std::optional<scheduler_ipc::BatchTokenIDOutput> make_batch_token_output(
    const SchedulerOutputBatch &output,
    std::span<const scheduler_ipc::RequestMetrics> metrics,
    std::span<const std::vector<scheduler_ipc::BatchTokenIDOutput::TokenLogprob>>
        logprobs,
    std::uint64_t epoch,
    const std::string &plan_digest) {
  if (output.events.empty()) {
    if (!metrics.empty()) {
      throw std::invalid_argument(
          "empty scheduler output cannot carry request metrics");
    }
    return std::nullopt;
  }
  if (metrics.size() != output.events.size() ||
      logprobs.size() != output.events.size()) {
    throw std::invalid_argument(
        "wire output requires one metric row per event");
  }
  scheduler_ipc::BatchTokenIDOutput wire;
  wire.plan_epoch = epoch;
  wire.plan_digest = plan_digest;
  for (std::size_t row = 0; row < output.events.size(); ++row) {
    const TokenOutputEvent &event = output.events[row];
    wire.request_ids.push_back(event.rid);
    std::vector<std::uint32_t> tokens;
    tokens.reserve(event.token_ids.size());
    for (const SchedulerTokenId token : event.token_ids) {
      if (token < 0 || token > static_cast<SchedulerTokenId>(
                                   std::numeric_limits<std::uint32_t>::max())) {
        throw std::out_of_range("output token is outside uint32 range");
      }
      tokens.push_back(static_cast<std::uint32_t>(token));
    }
    wire.output_token_ids.push_back(std::move(tokens));
    wire.output_logprobs.push_back(logprobs[row]);
    wire.finish_reasons.push_back(
        event.finished_reason
            ? std::optional<scheduler_ipc::FinishReason>(
                  translate_finish_reason(*event.finished_reason,
                                          event.token_ids))
            : std::nullopt);
    wire.metrics.push_back(metrics[row]);
  }
  scheduler_ipc::validate(wire);
  return wire;
}

std::optional<scheduler_ipc::BatchTokenIDOutput> make_batch_token_output(
    const SchedulerOutputBatch &output,
    std::span<const scheduler_ipc::RequestMetrics> metrics,
    std::uint64_t epoch, const std::string &plan_digest) {
  std::vector<std::vector<scheduler_ipc::BatchTokenIDOutput::TokenLogprob>>
      empty_logprobs(output.events.size());
  return make_batch_token_output(output, metrics, empty_logprobs, epoch,
                                      plan_digest);
}

namespace {



struct WorkerRuntimeMetrics {
  std::uint64_t epochs = 0;
  std::uint64_t max_batch_size = 0;
  std::uint64_t mixed_batch_size = 0;
  std::vector<std::uint64_t> batch_size_histogram;
  std::uint64_t timed_decode_tokens = 0;
  std::uint64_t decode_tokens_batch_ge_2 = 0;
  std::uint64_t prefill_forward_calls = 0;
  std::uint64_t prefill_rows = 0;
  std::uint64_t prefill_input_tokens = 0;
  std::uint64_t prefill_rows_in_packed_calls = 0;
  std::uint64_t max_prefill_batch_size = 0;
  std::uint64_t mixed_epochs = 0;
  std::uint64_t mixed_prefill_rows = 0;
  std::uint64_t mixed_decode_rows = 0;
  std::uint64_t preemption_count = 0;
  std::uint64_t prefix_cache_hits = 0;
  std::uint64_t prefix_snapshots = 0;
  std::uint64_t request_slots_high_watermark = 0;
  std::uint64_t kv_pages_high_watermark = 0;
  std::uint64_t kv_tokens_high_watermark = 0;
  std::uint64_t recurrent_slots_high_watermark = 0;
  std::uint64_t radix_locks_high_watermark = 0;
  std::uint64_t radix_snapshots_high_watermark = 0;
  std::uint64_t max_cuda_graph_nodes = 0;
  std::uint64_t cuda_graph_capture_count = 0;
  std::uint64_t cuda_graph_replay_count = 0;
  bool cuda_graph_used = false;
};

scheduler_ipc::RuntimeMetrics
make_runtime_metrics(const EpochResult &execution,
                     WorkerRuntimeMetrics &cumulative,
                     bool count_epoch = true) {
  if (count_epoch) {
    ++cumulative.epochs;
    if (cumulative.batch_size_histogram.size() <=
        execution.metrics.request_count) {
      cumulative.batch_size_histogram.resize(execution.metrics.request_count +
                                             1);
    }
    ++cumulative.batch_size_histogram[execution.metrics.request_count];
  }
  cumulative.max_batch_size = std::max<std::uint64_t>(
      cumulative.max_batch_size, execution.metrics.request_count);
  if (execution.mode == ForwardMode::MIXED) {
    cumulative.mixed_batch_size = std::max<std::uint64_t>(
        cumulative.mixed_batch_size, execution.metrics.request_count);
  }
  cumulative.prefix_cache_hits += execution.metrics.prefix_cache_hits;
  cumulative.prefix_snapshots += execution.metrics.prefix_snapshots_inserted;
  cumulative.timed_decode_tokens += execution.metrics.timed_decode_tokens;
  cumulative.decode_tokens_batch_ge_2 +=
      execution.metrics.decode_tokens_batch_ge_2;
  cumulative.prefill_forward_calls += execution.metrics.prefill_forward_calls;
  cumulative.prefill_rows += execution.metrics.prefill_rows;
  cumulative.prefill_input_tokens += execution.metrics.prefill_input_tokens;
  cumulative.prefill_rows_in_packed_calls +=
      execution.metrics.prefill_rows_in_packed_calls;
  cumulative.max_prefill_batch_size =
      std::max(cumulative.max_prefill_batch_size,
               execution.metrics.max_prefill_batch_size);
  cumulative.mixed_epochs += execution.metrics.mixed_epochs;
  cumulative.mixed_prefill_rows += execution.metrics.mixed_prefill_rows;
  cumulative.mixed_decode_rows += execution.metrics.mixed_decode_rows;
  cumulative.preemption_count += execution.metrics.preemption_count;
  cumulative.request_slots_high_watermark =
      std::max(cumulative.request_slots_high_watermark,
               execution.metrics.request_slots_high_watermark);
  cumulative.kv_pages_high_watermark =
      std::max(cumulative.kv_pages_high_watermark,
               execution.metrics.kv_pages_high_watermark);
  cumulative.kv_tokens_high_watermark =
      std::max(cumulative.kv_tokens_high_watermark,
               execution.metrics.kv_tokens_high_watermark);
  cumulative.recurrent_slots_high_watermark =
      std::max(cumulative.recurrent_slots_high_watermark,
               execution.metrics.recurrent_slots_high_watermark);
  cumulative.radix_locks_high_watermark =
      std::max(cumulative.radix_locks_high_watermark,
               execution.metrics.radix_locks_high_watermark);
  cumulative.radix_snapshots_high_watermark =
      std::max(cumulative.radix_snapshots_high_watermark,
               execution.metrics.radix_snapshots_high_watermark);
  cumulative.max_cuda_graph_nodes = std::max(
      cumulative.max_cuda_graph_nodes, execution.metrics.cuda_graph_nodes);
  cumulative.cuda_graph_used = cumulative.cuda_graph_used ||
                               execution.metrics.cuda_graph_used_this_epoch;
  cumulative.cuda_graph_capture_count =
      std::max(cumulative.cuda_graph_capture_count,
               execution.metrics.cuda_graph_capture_count);
  cumulative.cuda_graph_replay_count =
      std::max(cumulative.cuda_graph_replay_count,
               execution.metrics.cuda_graph_replay_count);
  scheduler_ipc::RuntimeMetrics result;
  result.scheduler_epochs = cumulative.epochs;
  result.max_batch_size = cumulative.max_batch_size;
  result.mixed_batch_size = cumulative.mixed_batch_size;
  result.batch_size_histogram = cumulative.batch_size_histogram;
  result.timed_decode_tokens = cumulative.timed_decode_tokens;
  result.decode_tokens_batch_ge_2 = cumulative.decode_tokens_batch_ge_2;
  result.prefill_forward_calls = cumulative.prefill_forward_calls;
  result.prefill_rows = cumulative.prefill_rows;
  result.prefill_input_tokens = cumulative.prefill_input_tokens;
  result.prefill_rows_in_packed_calls = cumulative.prefill_rows_in_packed_calls;
  result.max_prefill_batch_size = cumulative.max_prefill_batch_size;
  result.mixed_epochs = cumulative.mixed_epochs;
  result.mixed_prefill_rows = cumulative.mixed_prefill_rows;
  result.mixed_decode_rows = cumulative.mixed_decode_rows;
  result.preemption_count = cumulative.preemption_count;
  result.forward_mode = execution.mode;
  result.request_pool_capacity = execution.metrics.request_pool_capacity;
  result.request_pool_available = execution.metrics.request_pool_available;
  result.request_mapping_entries = execution.metrics.request_mapping_entries;
  result.request_mapping_cleared = execution.metrics.request_mapping_cleared;
  result.kv_page_size = execution.metrics.kv_page_size;
  result.kv_page_count = execution.metrics.kv_page_count;
  result.kv_available_pages = execution.metrics.kv_available_pages;
  result.kv_page_table_entries = execution.metrics.kv_page_table_entries;
  result.kv_page_table_cleared = execution.metrics.kv_page_table_cleared;
  result.mamba_state_capacity = execution.metrics.mamba_state_capacity;
  result.mamba_state_available = execution.metrics.mamba_state_available;
  result.mamba_state_cleared = execution.metrics.mamba_state_cleared;
  result.prefix_cache_hits = cumulative.prefix_cache_hits;
  result.prefix_snapshots_inserted = cumulative.prefix_snapshots;
  result.radix_cached_tokens = execution.metrics.radix_cached_tokens;
  result.radix_snapshot_count = execution.metrics.radix_snapshot_count;
  result.radix_splits = execution.metrics.radix_splits;
  result.radix_evictions = execution.metrics.radix_evictions;
  result.radix_lock_count = execution.metrics.radix_lock_count;
  result.radix_locks_cleared = execution.metrics.radix_locks_cleared;
  result.request_slots_high_watermark = cumulative.request_slots_high_watermark;
  result.kv_pages_high_watermark = cumulative.kv_pages_high_watermark;
  result.kv_tokens_high_watermark = cumulative.kv_tokens_high_watermark;
  result.recurrent_slots_high_watermark =
      cumulative.recurrent_slots_high_watermark;
  result.radix_locks_high_watermark = cumulative.radix_locks_high_watermark;
  result.radix_snapshots_high_watermark =
      cumulative.radix_snapshots_high_watermark;
  result.scheduling_seconds = execution.metrics.scheduling_seconds;
  result.model_seconds = execution.metrics.model_seconds;
  result.cuda_graph_used = cumulative.cuda_graph_used;
  result.cuda_graph_used_this_epoch =
      execution.metrics.cuda_graph_used_this_epoch;
  result.cuda_graph_captured_this_epoch =
      execution.metrics.cuda_graph_captured_this_epoch;
  result.cuda_graph_nodes = cumulative.max_cuda_graph_nodes;
  result.cuda_graph_capture_count = cumulative.cuda_graph_capture_count;
  result.cuda_graph_replay_count = cumulative.cuda_graph_replay_count;
  result.concurrent_batch_cuda_graph_used =
      execution.metrics.concurrent_batch_cuda_graph_used;
  result.flashinfer_allreduce_enabled =
      execution.metrics.flashinfer_allreduce_enabled;
  result.flashinfer_allreduce_calls =
      execution.metrics.flashinfer_allreduce_calls;
  return result;
}

} // namespace

class SchedulerLoop::Impl final {
public:
  struct Runtime {
    ReqPtr req;
    ResolvedSamplingParameters sampling;
    StopCriteria stop;
    std::vector<std::uint32_t> token_history;
    std::vector<scheduler_ipc::BatchTokenIDOutput::TokenLogprob> logprobs;
    // The resolved logprob start: the prompt length for output logprobs only,
    // -1 without return_logprob.
    std::int64_t logprob_start = -1;
    // Prompt logprobs over the prefill chunks, their final form once the prompt
    // is done, and whether an output carried them.
    std::vector<float> input_token_logprobs;
    std::vector<std::vector<std::pair<std::uint32_t, float>>> input_top_logprobs;
    std::optional<std::vector<scheduler_ipc::BatchTokenIDOutput::InputTokenLogprob>>
        input_logprobs;
    bool input_logprob_sent = false;
    // Speculative counters: spec_verify_ct, spec_num_correct_drafts and
    // spec_correct_drafts_histogram.
    std::int64_t spec_verify_ct = 0;
    std::int64_t spec_num_correct_drafts = 0;
    std::vector<std::int64_t> spec_correct_drafts_histogram;
    // EAGLE rounds run, and the output length at the end of the last round
    // and of the one before (the penalizers' one-round lag).
    std::int64_t spec_rounds = 0;
    std::size_t spec_end_before_last = 0;
    std::size_t spec_end_last = 0;
    std::unique_ptr<TokenConstraint> constraint;
    std::optional<RequestSlotLease> lease;
    // Its BatchedPenalizerOrchestrator row while it holds a request slot
    // (-1: no penalizer required).
    std::int64_t penalty_row = -1;
    // The stop tokens min_new_tokens masks.
    std::vector<std::int64_t> min_new_stop_ids;
    // The epoch whose batch produced its newest output token, and its output
    // length before that token (the penalizers' one-token lag).
    std::uint64_t last_token_epoch = 0;
    std::size_t outputs_before_last_token = 0;
    std::int64_t model_state_slot = -1;
    std::int64_t request_slot = -1;
    std::uint64_t request_generation = 0;
    std::int64_t recurrent_state_slot = -1;
    std::optional<std::int32_t> retained_mamba_slot;
    // The request's cache state (req_to_token row, recurrent slots, radix
    // lock), the prefix of that row ModelRunner has placed, whether the request
    // holds its request slot and radix lock (PrefillAdder admitted it) and
    // whether ModelRunner runs its external sequence.
    HybridCacheRequest cache;
    std::int64_t placed = 0;
    bool admitted = false;
    bool kv_active = false;
    bool cacheable = true;
    std::int64_t cached_tokens = 0;
    bool cache_breakdown_computed = false;
    std::uint64_t cached_tokens_device = 0;
    std::uint64_t cached_tokens_host = 0;
    std::uint64_t cached_tokens_storage = 0;
    Clock::time_point arrival = Clock::now();
    Clock::time_point wait_queue_entry;
    std::optional<Clock::time_point> first_scheduled;
    std::optional<Clock::time_point> first_token;
    std::optional<Clock::time_point> last_model_end;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    bool speculative_ready = false;
    // Before committing the last result, one more token already exhausted its
    // length budget. No rider is launched for that finish.
    bool last_output_finishes_by_length = false;

    Runtime(ReqPtr request, ResolvedSamplingParameters resolved, bool use_cache)
        : req(std::move(request)), sampling(std::move(resolved)),
          token_history(logical_tokens(*req)), cacheable(use_cache),
          arrival(Clock::now()) {}
  };

  struct PendingSpeculative {
    SpeculativeStep step;
    std::vector<ReqPtr> step_reqs;
    ScheduleBatch batch;
    HybridVerifyPlan cache_plan;  // the step's rows
    // Admission sees the running batch before the preceding result is
    // processed, as event_loop_overlap plans before pop_and_process.
    ScheduleBatch admission_batch;
    StepCounterBatch step_stats;
    std::unordered_map<std::string, GrammarAcceptedTokens> grammar_tokens;
  };
  // A launched ordinary greedy decode step (overlap scheduling); like
  // PendingSpeculative, `batch` is the scheduler batch it completes.
  struct PendingDecode {
    DecodeStep step;
    std::vector<ReqPtr> step_reqs;
    ScheduleBatch batch;
    HybridDecodePlan cache_plan;  // the step's rows
    std::uint64_t launch_epoch = 0;
    ScheduleBatch admission_batch;
    StepCounterBatch step_stats;
    bool delay_sample = false;  // device-input grammar step, sampled later
  };
  // Result processing deferred until after the next batch is prepared
  // (event_loop_overlap processes batch N after launching N + 1): the
  // cache_unfinished_req of a completed prompt (`finished` false, the
  // runtime still owns the cache row) or the cache_finished_req of a
  // request a forward step finished (its cache row moved here).
  struct PendingCacheResult {
    std::string rid;
    bool finished = false;
    HybridCacheRequest cache;
    std::vector<std::int64_t> key;
    bool insert = false;
  };

  Impl(std::unique_ptr<TpModelWorker> worker, SchedulerLoopConfig loop_config)
      : worker_(std::move(worker)), info_(require_worker(worker_).info()),
        schedule_(loop_config.schedule),
        request_pool_(require_worker(worker_).request_to_token_pool()),
        generation_config_(
            GenerationConfig::from_model_directory(loop_config.model_directory)),
        eos_token_ids_(
            generation_config_.merged_eos_token_ids(info_.eos_token_ids)),
        grammar_backend_(create_grammar_backend(loop_config.schedule.grammar_backend,
                             loop_config.model_directory, eos_token_ids_, info_.vocab_size)),
        grammar_manager_(*grammar_backend_),
        tokenizer_(loop_config.model_directory),
        think_end_ids_(
            scheduler_think_end_ids(loop_config.schedule.reasoning_parser, tokenizer_)),
        tp_rank_(loop_config.tp_rank),
        enable_metrics_(loop_config.schedule.enable_metrics),
        // A negative device keeps the loop's tensors on the host (a host-only
        // TpModelWorker, as the scheduler loop tests use).
        device_(loop_config.device < 0 ? at::Device(at::kCPU)
                                       : at::Device(at::kCUDA, loop_config.device)),
        max_sequence_length_(loop_config.max_sequence_length),
        cuda_graph_enabled_(!decode_cuda_graph_disabled(loop_config.schedule)),
        // The step API counts draft tokens without the root.
        speculative_num_draft_tokens_(
            info_.speculative.kind == TpModelWorker::Info::Speculative::Kind::kStep
                ? static_cast<std::size_t>(info_.speculative.num_draft_tokens - 1)
                : 0),
        deterministic_inference_(loop_config.deterministic_inference),
        speculative_algorithm_(loop_config.speculative_algorithm),
        rounds_(info_.speculative.kind == TpModelWorker::Info::Speculative::Kind::kDSparkRound),
        penalizers_(std::make_unique<BatchedPenalizerOrchestrator>(info_.vocab_size,
                                                                   device_)) {
    if (request_pool_.size() != checked_pool_size(info_.max_running_requests) ||
        request_pool_.max_context_length() < max_sequence_length_ ||
        request_pool_.req_to_token().device() != device_)
      throw std::invalid_argument("scheduler requires the runner's matching request pool");
    (void)info_.prefix_cache_coverage.key_limit(0, 0);
    const int device = loop_config.device;
    if (enable_metrics_ && device >= 0 && metrics_device_timer_enabled(
            std::getenv("SGLANG_ENABLE_METRICS_DEVICE_TIMER"))) {
      forward_pass_device_timer_ = std::make_shared<DeviceTimer>(
          [device] { return std::make_unique<CudaTimingInterval>(device); },
          [this](const std::string& category, double seconds) {
            metrics_reporter_.increment_forward_execution_seconds(category, seconds);
          });
      worker_->set_device_timer(forward_pass_device_timer_);
    }
    if (loop_config.schedule.enable_mixed_chunk && !info_.supports_mixed_forward)
      throw std::invalid_argument(
          "this model cannot forward mixed prefill-decode batches; omit "
          "--enable-mixed-chunk");
    const std::size_t max_running_requests = info_.max_running_requests;
    const bool enable_radix_cache = loop_config.enable_radix_cache;
    hicache_ = std::move(loop_config.hicache);
    hicache_world_size_ = loop_config.tp_size;
    hicache_storage_.served_model_name = std::move(loop_config.served_model_name);
    hicache_storage_.file_storage_path = std::move(loop_config.file_storage_path);
    hicache_storage_.enable_storage_metrics = loop_config.enable_metrics;
    const std::int64_t mamba_track_interval = loop_config.mamba_track_interval;
    std::int64_t chunked_prefill_size = loop_config.chunked_prefill_size;
    const std::int64_t page = info_.kv_page_size;
    // Cache components: FULL, then SWA for a hybrid sliding-window model, MAMBA
    // for a hybrid SSM one.
    HybridPrefixCacheConfig cache_config;
    cache_config.kv_slots = info_.kv_page_count * page;
    cache_config.page_size = page;
    cache_config.mamba_slots = info_.recurrent_state_capacity;
    cache_config.hybrid_cache_checkpoints_level = loop_config.hybrid_cache_checkpoints_level;
    cache_config.enable_mamba_extra_buffer = info_.enable_mamba_extra_buffer;
    cache_config.mamba_track_slots = mamba_tracking_slots(
        /*extra_buffer=*/true, !schedule_.disable_overlap_schedule);
    cache_config.sliding_window_size = info_.sliding_window_size;
    cache_config.swa_kv_slots = info_.swa_kv_page_count * page;
    // lcm(mamba_cache_chunk_size, page_size).
    cache_config.checkpoint_grid = std::lcm(info_.recurrent_chunk_size, page);
    // lcm(checkpoint grid, mamba_track_interval).
    if (mamba_track_interval <= 0)
      throw std::invalid_argument("--mamba-track-interval must be positive");
    cache_config.track_interval =
        std::lcm(cache_config.checkpoint_grid, mamba_track_interval);
    cache_config.enable_radix = enable_radix_cache;
    // Two verify allocations per decode.
    cache_config.decode_alloc_reserve =
        info_.speculative_enabled() ? 2 * info_.speculative.alloc_len_per_decode : 0;
    // DFlashDraftInputV2.prepare_for_decode's add_spec_decode_headroom_pages,
    // capped at the request table's row width (req_to_token.shape[1]).
    if (info_.speculative_enabled()) {
      cache_config.spec_decode_headroom_pages = loop_config.spec_decode_headroom_pages;
      cache_config.req_to_token_row_capacity = request_pool_.max_context_length();
    }
    // SWAChunkCache's extend arm of SWA eviction: the loop never prepares an
    // extend batch while another runs (only decode steps overlap, and never
    // with a chunked request), so it frees below the prefix, as with overlap
    // disabled.
    cache_config.enable_overlap = false;
    cache_ = std::make_unique<HybridPrefixCache>(
        cache_config,
        HybridStateOps{[this](std::int32_t source, std::int32_t target) {
                         worker_->copy_recurrent_slot(source, target);
                       },
                       [this](std::int32_t slot) {
                         worker_->clear_recurrent_slot(slot);
                       }});
    // --max-prefill-tokens (PrefillAdder's rem_input_tokens budget); the KV
    // pool bounds admission separately.
    max_prefill_tokens_ = loop_config.schedule.max_prefill_tokens;
    // --chunked-prefill-size, else the GPU-memory tier's default.
    if (chunked_prefill_size == 0)
      chunked_prefill_size =
          gpu_memory_tier(device_memory_capacity_mib(device),
                          loop_config.tp_size)
              .chunked_prefill_size;
    resolved_chunked_prefill_size_ = chunked_prefill_size;
    SchedulerConfig config =
        make_scheduler_config(page, max_prefill_tokens_, max_running_requests,
                              chunked_prefill_size, loop_config.schedule,
                              cache_config.sliding_window_size, cache_config.swa_kv_slots);
    // The next decode step's tokens per request: one, or with speculative
    // decoding get_alloc_reserve_per_decode, what each verify step allocates
    // ahead (new_tokens_required_next_decode's spec_v2 estimate, and the
    // decode reservations).
    config.decode_reserve_tokens =
        std::max<std::int64_t>(cache_config.decode_alloc_reserve, 1);
    // A draft sequence must not lag its target while another request is being
    // prefetched. Mixed speculative execution is not supported, so decode
    // pauses while the new prefill is admitted: every running row enters the
    // next MTP batch with aligned target and draft state.
    if (info_.speculative.kind == TpModelWorker::Info::Speculative::Kind::kStep)
      config.enable_mixed_prefill_decode = false;
    AdmissionHooks hooks;
    hooks.admission_begin = [this](std::size_t waiting) {
      cache_->mamba_alloc_group_begin(static_cast<std::int64_t>(waiting));
    };
    hooks.admission_end = [this] { cache_->mamba_alloc_group_end(); };
    hooks.match_prefix = [this](Req &req) {
      Runtime &runtime = runtimes_.at(req.rid);
      const std::vector<std::int64_t> key = cache_key(req);
      runtime.cache.extra_key = req.extra_key;
      const std::int64_t max_prefix = max_prefix_len(req, runtime, key);
      req.num_matched_prefix_tokens =
          cache_->match(runtime.cache, key, max_prefix);
      req.host_hit_length = runtime.cache.host_hit_length;
      req.mamba_host_hit_length = runtime.cache.mamba_host_hit_length;
      req.host_loaded_length = 0;
      req.window_host_hit_lengths.clear();
      for (std::size_t i = 0; i < runtime.cache.window_host_hit_lengths.size(); ++i)
        if (runtime.cache.window_host_hit_lengths[i] > 0)
          req.window_host_hit_lengths[unified_cache::to_string(
              static_cast<unified_cache::ComponentType>(i))] =
              runtime.cache.window_host_hit_lengths[i];
    };
    hooks.not_admitted = [this](Req &req) {
      cache_->not_admitted(runtimes_.at(req.rid).cache);
    };
    // PrefillAdder's rem_total_tokens reads the allocator and the tree live, so
    // the locks admission takes move it: lock_prefix holds the matched node
    // across the budget check, and the admit hook keeps it locked for the
    // admitted request.
    // A matched prefix is then not counted as evictable space for its own
    // extend, nor for the requests admitted after it in the same pass.
    hooks.observe_resources = [this] { return observe_resources(); };
    hooks.lock_prefix = [this](Req &req) -> std::function<void()> {
      HybridCacheRequest *row = &runtimes_.at(req.rid).cache;
      const auto anchor = row->last_node;
      const DecLockRefParams receipt = cache_->lock_matched(*row);
      return [this, anchor, receipt] {
        if (anchor && cache_->tree()) cache_->tree()->dec_lock_ref(*anchor, receipt);
      };
    };
    hooks.init_load_back = [this](Req &req) {
      auto& row = runtimes_.at(req.rid).cache;
      auto loaded = cache_->init_load_back(row);
      if (loaded && row.mamba >= 0)
        req.kv.recurrent_pool_idx = static_cast<std::size_t>(row.mamba);
      return loaded;
    };
    hooks.admit = [this](Req &req) {
      cache_->admit(runtimes_.at(req.rid).cache);
      // Admitted requests drop their retry; the admission accounting closes the
      // storage wait budget.
      if (auto *tree = storage_tree()) {
        tree->storage_prefetch_retries().cancel(req.rid);
        tree->finish_storage_prefetch_admission(cache_request_handle(req));
      }
    };
    // L3 storage: lookups on enqueue and their admission gate.
    hooks.enqueue_prefetch = [this](Req &req) { prefetch_kvcache(req); };
    hooks.storage_prefetch_ready = [this](Req &req) {
      auto *tree = storage_tree();
      if (!tree) return true;
      const auto handle = cache_request_handle(req);
      if (!tree->check_prefetch_progress(handle)) return false;
      // The L3-loaded span keeps its absolute start, so the tier split
      // survives L3-tail eviction.
      const auto [loaded_tokens, loaded_start] = tree->pop_prefetch_loaded_span(handle);
      if (loaded_tokens > 0) {
        req.storage_hit_length = loaded_tokens;
        req.storage_hit_start = loaded_start;
        req.host_hit_is_storage = false;
      }
      return true;
    };
    hooks.prefetch_after_device_hit_loss = [this](Req &req) {
      return prefetch_after_device_hit_loss(req);
    };
    hooks.ready_to_load_host_cache = [this] {
      auto* tree = cache_->tree();
      worker_->register_hicache_layer_transfer_counter(
          tree ? tree->layer_done_counter() : nullptr);
      return tree ? tree->ready_to_load_host_cache() : -1;
    };
    // The decode capacity check and release_req run against the prefix cache
    // whenever the scheduler calls them, so retraction and preemption act on
    // the cache call for call.
    RetractionHooks retraction;
    retraction.check_decode_capacity = [this](std::int64_t num_tokens) {
      return cache_->check_decode_capacity(num_tokens);
    };
    retraction.release_req = [this, steps = config.retract_decode_steps](
                                 const ReqPtr &req, std::size_t remaining) {
      // release_kv_cache(is_insert=False), then evict for the remaining
      // requests' next SGLANG_RETRACT_DECODE_STEPS tokens.
      release_cache(runtimes_.at(req->rid), false);
      if (enable_metrics_)
        metrics_reporter_.increment_retracted_reqs(req->origin_input_ids.size(), req->output_ids.size());
      cache_->evict_from_tree_cache(static_cast<std::int64_t>(remaining) * steps);
    };
    // update_running_batch's retraction warning, with the KV tokens (and, for
    // a hybrid pool, recurrent slots) the retraction freed.
    retraction.retraction_started = [this] {
      retract_kv_before_ = cache_->available_kv();
      retract_mamba_before_ = cache_->available_mamba();
    };
    retraction.retraction_finished = [this](const RetractDecodeResult& result, double old_ratio) {
      if (tp_rank_ != 0) return;
      std::ostringstream message;
      message << (result.fitted ? "Testing retraction. " : "KV cache pool is full. Retract requests. ")
              << "#retracted_reqs: " << result.retracted.size()
              << ", #new_tokens_gained: " << cache_->available_kv() - retract_kv_before_;
      if (cache_->config().mamba_slots > 0)
        message << ", #mamba_num_gained: " << cache_->available_mamba() - retract_mamba_before_;
      if (!result.fitted)
        message << std::fixed << std::setprecision(4) << ", #new_token_ratio: " << old_ratio
                << " -> " << result.new_token_ratio;
      std::cerr << message.str() << std::endl;
    };
    config.random_seed = loop_config.random_seed;
    if (!enable_radix_cache && (config.policy == SchedulePolicyKind::kLongestPrefixMatch ||
        config.policy == SchedulePolicyKind::kDfsWeight || config.policy == SchedulePolicyKind::kHrrn))
      config.policy = SchedulePolicyKind::kFcfs;
    PrefixObserver observe = [this](const Req &req) {
      auto &runtime = runtimes_.at(req.rid);
      auto key = req.origin_input_ids;
      key.insert(key.end(), req.output_ids.begin(), req.output_ids.end());
      if (!runtime.cacheable || !cache_->tree()) return PrefixObservation{};
      auto max_prefix_len = std::max<std::int64_t>(0, static_cast<std::int64_t>(key.size()) - 1);
      if (runtime.sampling.return_logprobs && runtime.logprob_start >= 0)
        max_prefix_len = std::min(max_prefix_len, runtime.logprob_start);
      if (info_.prefix_cache_coverage.replay_tail_tokens > 0) {
        max_prefix_len = info_.prefix_cache_coverage.key_limit(
            static_cast<std::int64_t>(key.size()), max_prefix_len,
            req.prefix_cache_record_ownership);
        key.resize(static_cast<std::size_t>(max_prefix_len));
      }
      const auto hit = cache_->tree()->match_prefix(key, req.extra_key);
      const auto device_prefix_len = static_cast<std::int64_t>(hit.device_indices.size());
      return PrefixObservation{std::min(device_prefix_len, max_prefix_len),
                               hit.last_node, device_prefix_len};
    };
    DfsOrder dfs = [this](const std::vector<ReqPtr> &reqs) {
      std::vector<RadixNodeId> nodes;
      for (const auto &req : reqs) nodes.push_back(req->last_node.value_or(cache_->tree()->root_id()));
      return cache_->tree()->dfs_weight_order(nodes);
    };
    scheduler_ = std::make_unique<Scheduler>(config, std::move(observe),
                                             std::move(hooks), std::move(retraction), std::move(dfs));
    if (auto* ngram = dynamic_cast<NGRAMWorker*>(worker_.get())) {
      external_corpus_manager_ = std::make_unique<ExternalCorpusManager>(ExternalCorpusManager::Worker{
          [ngram](const auto& id, const auto& chunks) { return ngram->add_external_corpus(id, chunks); },
          [ngram](const auto& id, auto count) { ngram->commit_corpus_load(id, count); },
          [ngram](const auto& id) { ngram->remove_external_corpus(id); },
          [ngram] { return ngram->list_external_corpora(); }},
          [this](auto result, const auto&) { corpus_replies_.push_back({std::move(result)}); });
    }
  }

  ~Impl() {
    for (auto &[rid, runtime] : runtimes_) {
      (void)rid;
      release_runtime(runtime);
    }
  }

  static std::int64_t checked_pool_size(std::size_t value) {
    if (value == 0 ||
        value > static_cast<std::size_t>(
                    std::numeric_limits<std::int64_t>::max() - 1)) {
      throw std::invalid_argument(
          "max_running_requests must fit a positive int64");
    }
    return static_cast<std::int64_t>(value);
  }

  static TpModelWorker &require_worker(const std::unique_ptr<TpModelWorker> &worker) {
    if (!worker)
      throw std::invalid_argument("the scheduler loop needs a model worker");
    return *worker;
  }

  // The radix key: prompt + outputs.
  // Keep one token to compute, and stop at the first prompt logprob.
  std::int64_t max_prefix_len(const Req &req, const Runtime &runtime,
                              const std::vector<std::int64_t> &key) const {
    std::int64_t max_prefix = static_cast<std::int64_t>(key.size()) - 1;
    if (runtime.sampling.return_logprobs && runtime.logprob_start >= 0)
      max_prefix = std::min(max_prefix, runtime.logprob_start);
    max_prefix = runtime.cacheable ? std::max<std::int64_t>(max_prefix, 0) : 0;
    return info_.prefix_cache_coverage.key_limit(
        static_cast<std::int64_t>(key.size()), max_prefix, req.prefix_cache_record_ownership);
  }

  // The tree while an L3 backend is attached.
  UnifiedRadixCache *storage_tree() const {
    auto *tree = cache_->tree();
    return tree && tree->enable_storage() ? tree : nullptr;
  }
  // The attempt stays 0: only PD prefill advances it.
  static CacheRequestHandle cache_request_handle(const Req &req) { return {req.rid, 0}; }

  // Cache host-memory mode: match without a copy-on-write slot, then query
  // storage for the span past the device and host hit when its anchor is backed
  // up (write-through prefixes are contiguous from the root, so an unbacked
  // anchor is a guaranteed miss).
  void prefetch_kvcache(Req &req, std::optional<std::int64_t> storage_hit_end = {}) {
    auto *tree = storage_tree();
    if (!tree) return;
    const auto found = runtimes_.find(req.rid);
    if (found == runtimes_.end()) return;
    const std::vector<std::int64_t> key = cache_key(req);
    const std::int64_t max_prefix = max_prefix_len(req, found->second, key);
    const std::vector<std::int64_t> prefix(key.begin(), key.begin() + max_prefix);
    const UnifiedMatchResult match = tree->match_prefix(prefix, req.extra_key);
    const std::int64_t matched_len =
        static_cast<std::int64_t>(match.device_indices.size()) + match.host_hit_length;
    req.storage_prefetch_last_match_len = matched_len;
    const RadixNodeId last_host_node = match.last_host_node;
    if (!tree->is_backuped(last_host_node) && last_host_node != tree->root_id()) return;
    // storage_prefetch_end: the span stops where the match key stops.
    std::vector<std::int64_t> new_input_tokens;
    if (max_prefix > matched_len)
      new_input_tokens.assign(key.begin() + matched_len, key.begin() + max_prefix);
    std::optional<std::vector<std::string>> prefix_keys;
    if (tree->hicache_storage_pass_prefix_keys())
      prefix_keys = tree->get_prefix_hash_values(last_host_node);
    tree->prefetch_from_storage(
        cache_request_handle(req), last_host_node, std::move(new_input_tokens),
        tree->get_last_hash_value(last_host_node), std::move(prefix_keys), matched_len,
        req.extra_key.empty() ? std::nullopt : std::optional<std::string>(req.extra_key),
        storage_hit_end);
  }

  void retry_storage_prefetch(Req &req, std::optional<std::int64_t> storage_hit_end = {}) {
    ++req.storage_prefetch_retry_attempts;
    if (req.storage_prefetch_retry_attempts >= hicache_.hicache_storage_prefetch_retry_max_attempts)
      std::cerr << "HiCache storage prefetch reissue cap reached req=" << req.rid
                << " attempts=" << req.storage_prefetch_retry_attempts
                << "; the request is admitted without further L3 lookups\n";
    prefetch_kvcache(req, storage_hit_end);
  }

  // Runs the due L3 retry attempts in waiting-queue order.
  void process_storage_prefetch_retries() {
    auto *tree = storage_tree();
    if (!tree) return;
    for (auto &[req, storage_hit_end] : tree->storage_prefetch_retries().pop_ready(
             scheduler_->waiting_queue(), hicache_.hicache_storage_prefetch_retry_poll_interval,
             hicache_.hicache_storage_prefetch_retry_max_attempts))
      retry_storage_prefetch(*req, storage_hit_end);
  }

  // Re-queries an L3 range newly exposed by queue-time device eviction.
  bool prefetch_after_device_hit_loss(Req &req) {
    if (!storage_tree()) return false;
    const auto previous = req.storage_prefetch_last_match_len;
    if (!previous || *previous == 0) return false;
    const std::int64_t current = req.num_matched_prefix_tokens + req.host_hit_length;
    if (current >= *previous) return false;
    if (req.storage_prefetch_retry_attempts >= hicache_.hicache_storage_prefetch_retry_max_attempts) {
      // Past the re-issue cap the shorter live match is admitted as is.
      req.storage_prefetch_last_match_len = current;
      return false;
    }
    std::cerr << "HiCache device prefix shrank before admission req=" << req.rid
              << " lookup_match=" << *previous << " current_match=" << current
              << "; reissuing storage lookup\n";
    retry_storage_prefetch(req);
    return true;
  }

  static std::vector<std::int64_t> cache_key(const Req &req) {
    std::vector<std::int64_t> key;
    key.reserve(req.origin_input_ids.size() + req.output_ids.size());
    key.insert(key.end(), req.origin_input_ids.begin(), req.origin_input_ids.end());
    key.insert(key.end(), req.output_ids.begin(), req.output_ids.end());
    return key;
  }

  ResourceObservation observe_resources() const {
    // With SWA: the full pool's counts, then the SWA pool's
    // (swa_available_size, swa_evictable_size); -1 without one.
    return ResourceObservation{
        .available_kv_tokens = cache_->available_kv(),
        .evictable_kv_tokens = cache_->evictable_kv(),
        .available_swa_tokens = cache_->available_swa(),
        .evictable_swa_tokens = cache_->evictable_swa(),
        .available_request_slots =
            static_cast<std::int64_t>(request_pool_.available_size()),
        .available_recurrent_slots = info_.recurrent_state_capacity > 0
                                         ? cache_->available_mamba() + cache_->evictable_mamba()
                                         : -1,
        .available_prefill_workspace_tokens = max_prefill_tokens_,
    };
  }

  void capture_high_water(EpochMetrics &metrics) const {
    const std::uint64_t request_slots = static_cast<std::uint64_t>(
        request_pool_.size() -
        static_cast<std::int64_t>(request_pool_.available_size()));
    const std::int64_t page = info_.kv_page_size;
    const std::uint64_t kv_pages = static_cast<std::uint64_t>(
        info_.kv_page_count - cache_->available_kv() / page);
    const std::uint64_t recurrent_slots = static_cast<std::uint64_t>(
        cache_->config().mamba_slots - cache_->available_mamba());
    metrics.request_slots_high_watermark =
        std::max(metrics.request_slots_high_watermark, request_slots);
    metrics.kv_pages_high_watermark =
        std::max(metrics.kv_pages_high_watermark, kv_pages);
    metrics.kv_tokens_high_watermark =
        std::max(metrics.kv_tokens_high_watermark,
                 kv_pages * static_cast<std::uint64_t>(info_.kv_page_size));
    metrics.recurrent_slots_high_watermark =
        std::max(metrics.recurrent_slots_high_watermark, recurrent_slots);
    const UnifiedRadixCache *tree = cache_->tree();
    metrics.radix_locks_high_watermark =
        std::max(metrics.radix_locks_high_watermark, radix_lock_count());
    metrics.radix_snapshots_high_watermark = std::max<std::uint64_t>(
        metrics.radix_snapshots_high_watermark,
        tree ? static_cast<std::uint64_t>(tree->total_mamba_size()) : 0);
  }

  // Locked (protected) KV tokens and recurrent checkpoints.
  [[nodiscard]] std::uint64_t radix_lock_count() const {
    const UnifiedRadixCache *tree = cache_->tree();
    return tree ? static_cast<std::uint64_t>(tree->full_protected_size() +
                                             tree->mamba_protected_size())
                : 0;
  }

  // With nothing left to schedule, there is no next batch to wait for: the last
  // result is processed at once.
  void observe_after_epoch(EpochMetrics &metrics) {
    const bool idle =
        !pending_speculative_ && !pending_decode_ && !pending_extend_ &&
        std::all_of(runtimes_.begin(), runtimes_.end(), [](const auto &entry) {
          return entry.second.req->finished();
        });
    if (idle)
      process_pending_results();
    capture_runtime_observation(metrics);
  }

  void capture_runtime_observation(EpochMetrics &metrics) const {
    metrics.resources_after = observe_resources();
    metrics.request_pool_capacity =
        static_cast<std::uint64_t>(request_pool_.size());
    metrics.request_pool_available =
        static_cast<std::uint64_t>(request_pool_.available_size());
    metrics.request_mapping_entries = request_pool_.mapped_token_count();
    metrics.request_mapping_cleared = metrics.request_mapping_entries == 0;
    metrics.kv_page_size = info_.kv_page_size;
    metrics.kv_page_count = info_.kv_page_count;
    metrics.kv_available_pages = cache_->available_kv() / info_.kv_page_size;
    // From the host page bookkeeping: a device read here would wait for a
    // launched speculative step.
    metrics.kv_page_table_entries =
        static_cast<std::uint64_t>(worker_->kv_page_table_entries());
    metrics.kv_page_table_cleared = metrics.kv_page_table_entries == 0;
    // Radix counts: cached tokens, cached recurrent checkpoints and locked
    // (protected) tokens; the unified tree keeps no split or eviction counters.
    const UnifiedRadixCache *tree = cache_->tree();
    metrics.mamba_state_capacity = cache_->config().mamba_slots;
    metrics.mamba_state_available = cache_->available_mamba();
    metrics.radix_cached_tokens = tree ? tree->total_size() : 0;
    metrics.radix_snapshot_count =
        tree ? static_cast<std::size_t>(tree->total_mamba_size()) : 0;
    metrics.radix_splits = 0;
    metrics.radix_evictions = 0;
    metrics.radix_lock_count = radix_lock_count();
    metrics.radix_locks_cleared = metrics.radix_lock_count == 0;
    metrics.mamba_state_cleared =
        metrics.mamba_state_available +
            static_cast<std::int64_t>(metrics.radix_snapshot_count) ==
        metrics.mamba_state_capacity;
    const DecodeGraphState graph_state = worker_->decode_cuda_graph_state();
    metrics.cuda_graph_capture_count = graph_state.capture_count;
    metrics.cuda_graph_replay_count = graph_state.replay_count;
    metrics.flashinfer_allreduce_enabled =
        worker_->flashinfer_allreduce_enabled();
    metrics.flashinfer_allreduce_calls = worker_->flashinfer_allreduce_calls();
    capture_high_water(metrics);
  }

  std::vector<BatchRowView>
  views_for(const ScheduleBatch &batch, bool allow_missing = false) const {
    std::vector<BatchRowView> result;
    result.reserve(batch.reqs.size());
    for (const ReqPtr &req : batch.reqs) {
      const auto found = runtimes_.find(req->rid);
      if (found == runtimes_.end() || !found->second.lease) {
        if (!allow_missing) {
          throw std::logic_error("scheduler request has no runtime ownership");
        }
        result.push_back(
            {req->rid,
             -1,
             {},
             req->sampling_seed,
             found == runtimes_.end() ? false : found->second.cacheable,
             -1,
             found != runtimes_.end() && found->second.sampling.is_greedy(),
             found == runtimes_.end()
                 ? 1.0F
                 : found->second.sampling.repetition_penalty,
             true});
      } else {
        result.push_back({req->rid, found->second.model_state_slot,
                          std::span<const std::int32_t>(found->second.cache.kv),
                          req->sampling_seed,
                          found->second.cacheable,
                          found->second.recurrent_state_slot,
                          found->second.sampling.is_greedy(),
                          found->second.sampling.repetition_penalty, true});
        // A worker without prompt logprobs gets no logprob rows: its
        // requests' output logprobs come from the Sampler.
        if (info_.supports_input_logprobs && found->second.sampling.return_logprobs) {
          result.back().return_logprob = true;
          result.back().logprob_start_len = found->second.logprob_start;
          result.back().top_logprobs_num =
              static_cast<std::int32_t>(found->second.sampling.top_logprobs);
        }
      }
    }
    return result;
  }

  bool submit(const scheduler_ipc::TokenizedGenerateReqInput &input) {
    if (hicache_.enable_hierarchical_cache && !hicache_initialized_)
      throw std::logic_error("HiCache startup must complete before request admission");
    scheduler_ipc::validate(input);
    if (input.mm_inputs && info_.speculative_enabled() &&
        info_.image_speculative_mode!=ImageSpeculativeMode::PrefillOnly)
      throw std::invalid_argument("image inputs with speculative decoding are unsupported");
    if (runtimes_.contains(input.request_id))
      return false;
    ResolvedSamplingParameters sampling =
        resolve_scheduler_ipc_sampling(generation_config_, input.sampling);
    std::vector<SchedulerTokenId> prompt(input.prompt_token_ids.begin(),
                                         input.prompt_token_ids.end());
    std::shared_ptr<MultimodalProcessorOutput> mm_inputs;
    if (input.mm_inputs) {
      mm_inputs=std::make_shared<MultimodalProcessorOutput>(*input.mm_inputs);
      mm_inputs->finalize();
      prompt=mm_inputs->padded_input_ids;
    }
    // TokenizerManager's context validation runs before this. The scheduler
    // still clips to its stricter request and page-reserve admission bounds.
    const auto input_len = static_cast<std::int64_t>(prompt.size());
    const std::int64_t page = info_.kv_page_size;
    const std::int64_t total_tokens = info_.kv_page_count * page;
    const std::int64_t max_req_len =
        std::min(max_sequence_length_ - 1, total_tokens - 1);
    const RequestTokenLimits limits = init_req_max_new_tokens(
        input.sampling.max_new_tokens, sampling.min_new_tokens, input_len,
        max_req_len, total_tokens, page);
    sampling.min_new_tokens = limits.min_new_tokens;
    auto req = std::make_shared<Req>(input.request_id, std::move(prompt),
                                     limits.max_new_tokens);
    req->ignore_eos = sampling.ignore_eos;
    req->mm_inputs=std::move(mm_inputs);
    if (req->mm_inputs)
      req->extra_key=multimodal_cache_namespace(req->mm_inputs->mm_items);
    req->priority = input.priority;
    req->routing_key = input.routing_key;
    if (!req->priority && schedule_.enable_priority_scheduling)
      req->priority = schedule_.default_priority_value;
    req->sampling_seed = sampling.seed.value_or(kDefaultSamplingSeed);
    auto [position, inserted] = runtimes_.try_emplace(
        input.request_id, req, std::move(sampling), input.cacheable);
    if (!inserted)
      return false;
    Runtime &runtime = position->second;
    // handle_generate_request: logprob_start_len is ignored without
    // return_logprob, and -1 returns output logprobs only.
    if (runtime.sampling.return_logprobs)
      runtime.logprob_start = input.logprob_start_len == -1 ? input_len : input.logprob_start_len;
    runtime.stop = make_stop_criteria(runtime.sampling, eos_token_ids_, req->max_new_tokens);
    // The Sampler masks stop tokens until min_new_tokens, so the finish check
    // needs no gate.
    runtime.stop.min_new_tokens = 0;
    runtime.min_new_stop_ids = runtime.sampling.min_new_tokens_stop_ids(eos_token_ids_);
    // A request the scheduler cannot serve finishes alone with an abort and
    // HTTP 400; the others keep running.
    std::optional<std::string> refusal;
    // Speculative verification has no min_p filter, so such a request is
    // refused before the other checks.
    if (!speculative_algorithm_.empty() && runtime.sampling.min_p > 0.0F) {
      refusal = "min_p is not supported with " + speculative_algorithm_ +
                " speculative decoding; disable min_p or speculative decoding.";
    } else if (input_len >= max_req_len - 5) {
      // validate_input_length against max_req_input_len.
      refusal = "Input length (" + std::to_string(input_len) +
                " tokens) exceeds the maximum allowed length (" +
                std::to_string(max_req_len - 5) +
                " tokens). Use a shorter input or enable --allow-auto-truncate.";
    } else if (runtime.logprob_start > input_len) {
      refusal = "req.logprob_start_len=" + std::to_string(runtime.logprob_start) +
                " is higher than the number of input tokens len(req.origin_input_ids)=" +
                std::to_string(input_len) + ". Please use a smaller logprob_start_len.";
    } else if (!info_.supports_input_logprobs && runtime.logprob_start >= 0 &&
               runtime.logprob_start < input_len) {
      refusal = "Prompt input logprobs (logprob_start_len) are not supported by this "
                "model's worker; omit logprob_start_len to get output logprobs.";
    } else if (std::any_of(runtime.sampling.stop_token_ids.begin(),
                           runtime.sampling.stop_token_ids.end(),
                           [&](std::int64_t token) { return token >= info_.vocab_size; })) {
      refusal = "stop_token_ids contains an ID outside the model vocabulary";
    } else if (deterministic_inference_ && runtime.sampling.min_p > 0.0F) {
      // top_k_top_p_min_p_sampling_from_probs_torch asserts that min_p never
      // meets a sampling seed, which deterministic inference always sets.
      refusal =
          "min_p is not supported with --enable-deterministic-inference (with a "
          "sampling seed, multinomial_with_seed would sample from unnormalized "
          "probabilities)";
    }
    if (refusal) {
      req->finished_reason =
          FinishReason{FinishReason::Kind::kAbort, *refusal, std::nullopt, 400};
      refused_.push_back(input.request_id);
      return true;
    }
    if (grammar_manager_.process_req_with_grammar(req, runtime.sampling.constraint_kind,
                                                  runtime.sampling.constraint, runtime.constraint))
      return true;
    init_reasoning_grammar(runtime);
    return add_request_to_queue(req);
  }

  // A full-assistant grammar covers the reasoning block itself.
  void init_reasoning_grammar(Runtime& runtime) {
    if (runtime.constraint && !think_end_ids_.empty() &&
        runtime.sampling.constraint_kind != "full_assistant_ebnf")
      runtime.constraint = wrap_reasoning_constraint(std::move(runtime.constraint),
          think_end_ids_, runtime.sampling.require_reasoning);
  }

  bool add_request_to_queue(const ReqPtr& req) {
    if (auto rejected = scheduler_->abort_on_queued_limit(req)) {
      release_runtime(runtimes_.at(rejected->rid));
      refused_.push_back(rejected->rid);
      if (rejected == req) return true;
    }
    if (req->finished()) {
      RequestRetirer::settle_output(req);
      refused_.push_back(req->rid);
      return true;
    }
    if (!scheduler_->submit(req)) {
      runtimes_.erase(req->rid);
      return false;
    }
    if (enable_metrics_)
      runtimes_.at(req->rid).wait_queue_entry = Clock::now();
    return true;
  }

  void get_ready_grammar_requests() {
    if (!grammar_manager_.has_waiting_grammars()) return;
    for (auto& ready : grammar_manager_.get_ready_grammar_requests()) {
      auto& runtime = runtimes_.at(ready.req->rid);
      runtime.constraint = std::move(ready.grammar);
      init_reasoning_grammar(runtime);
      if (!add_request_to_queue(ready.req))
        throw std::logic_error("duplicate request leaving grammar queue");
    }
  }

  // ModelRunner's side of a request: its external sequence and request
  // slot.
  void release_runner(Runtime &runtime) noexcept {
    if (runtime.kv_active) {
      try {
        worker_->end_kv_sequence(runtime.model_state_slot);
      } catch (...) {
      }
      runtime.kv_active = false;
    }
    if (runtime.retained_mamba_slot) {
      cache_->release_mamba_slot(*runtime.retained_mamba_slot);
      runtime.retained_mamba_slot.reset();
    }
    if (runtime.lease) {
      try {
        runtime.lease->cancel();
      } catch (...) {
      }
      runtime.lease.reset();
    }
    if (runtime.penalty_row >= 0) {
      try {
        penalizers_->release(runtime.penalty_row);
      } catch (...) {
      }
      runtime.penalty_row = -1;
    }
    runtime.model_state_slot = -1;
    runtime.placed = 0;
    if (runtime.req) {
      runtime.req->kv.req_pool_idx.reset();
      runtime.req->kv.recurrent_pool_idx.reset();
      runtime.req->kv.request_slot_reserved = false;
      runtime.req->kv.recurrent_slot_reserved = false;
    }
  }

  // release_kv_cache: cache_finished_req (insert) or the release of a
  // retracted or aborted request.
  void release_cache(Runtime &runtime, bool insert) noexcept {
    try {
      // Abandon the storage attempt; a completed attempt holds no prefetch
      // state, so every exit may drop it.
      if (auto *tree = storage_tree()) tree->abandon_attempt(cache_request_handle(*runtime.req));
      if (runtime.admitted) {
        const bool retain_slot = runtime.cache.mamba >= 0 && runtime.kv_active &&
                                 in_pending_step(runtime.req->rid);
        runtime.retained_mamba_slot = cache_->release(
            runtime.cache, cache_key(*runtime.req), insert && runtime.cacheable, retain_slot);
      } else {
        cache_->not_admitted(runtime.cache);  // matched, never admitted
      }
    } catch (...) {
    }
    runtime.cache = HybridCacheRequest{.extra_key = runtime.req->extra_key};
    runtime.admitted = false;
  }

  void release_runtime(Runtime &runtime) noexcept {
    release_cache(runtime, false);
    release_runner(runtime);
  }

  // A request a forward step finished (stop or length): its cache row is
  // released with the step's result processing, after the next batch is
  // prepared, as is an aborted request whose step ran (ResourceRelease::
  // insert). Retracted and preempted requests release at once without
  // inserting (the scheduler's release_req hook), and so do requests
  // aborted before their step ran.
  static bool finished_by_forward(const Req &req) {
    return req.finished() && req.finished_reason &&
           req.finished_reason->kind != FinishReason::Kind::kAbort &&
           req.finished_reason->kind != FinishReason::Kind::kError &&
           req.finished_reason->kind != FinishReason::Kind::kResourceExhausted;
  }

  void apply_releases(std::span<const ResourceRelease> releases) {
    for (const ResourceRelease &release : releases) {
      const auto found = runtimes_.find(release.rid);
      if (found == runtimes_.end())
        continue;
      Runtime &runtime = found->second;
      // A stop or length finish, or an abort whose step ran
      // (release.insert): cache_finished_req with that step's result.
      if (runtime.admitted && (finished_by_forward(*runtime.req) || release.insert)) {
        pending_results_.push_back({release.rid, true, std::move(runtime.cache),
                                    cache_key(*runtime.req), runtime.cacheable});
        runtime.cache = HybridCacheRequest{.extra_key = runtime.req->extra_key};
        runtime.admitted = false;
      } else {
        release_cache(runtime, false);
      }
      // A launched step still writes this request's KV and state: end its
      // ModelRunner sequence once that step is collected. A request finished in
      // batch N is released after batch N + 1, which it rode in.
      if (in_pending_step(release.rid)) {
        deferred_releases_.push_back(release);
        continue;
      }
      release_runner(runtime);
    }
  }

  // Result processing of the previous batch, in one allocator free group.
  void process_pending_results() {
    if (pending_results_.empty())
      return;
    std::vector<PendingCacheResult> results;
    results.swap(pending_results_);
    cache_->free_group_begin();
    for (PendingCacheResult &result : results) {
      if (result.finished) {
        // Cache the completed prefix on schedule, but the successor may
        // still carry the old external sequence. Admission and L3 load-back
        // must not obtain its working slot until ModelRunner disowns it.
        Runtime* owner = nullptr;
        if (result.cache.mamba >= 0) {
          const auto found = runtimes_.find(result.rid);
          if (found != runtimes_.end() && found->second.kv_active)
            owner = &found->second;
        }
        const auto retained_slot = cache_->release(result.cache, result.key, result.insert,
                                                    owner != nullptr);
        if (owner) owner->retained_mamba_slot = retained_slot;
        continue;
      }
      const auto found = runtimes_.find(result.rid);
      if (found == runtimes_.end() || !found->second.admitted ||
          found->second.req->finished())
        continue;
      cache_unfinished(found->second);
    }
    cache_->free_group_end();
  }

  // cache_unfinished_req, then ModelRunner follows the row onto the tree's
  // KV for the newly cached prefix.
  void cache_unfinished(Runtime &runtime) {
    if (!runtime.cacheable) {
      // Radix cache off or a non-cacheable request: nothing is inserted,
      // but the row's out-of-window SWA slots go back now, as with an insert.
      cache_->free_unfinished_window(
          runtime.cache, static_cast<std::int64_t>(runtime.req->origin_input_ids.size() +
                                                   runtime.req->output_ids.size()));
      return;
    }
    const std::int64_t before = runtime.cache.cache_protected_len;
    cache_->cache_unfinished(runtime.cache, cache_key(*runtime.req));
    const std::int64_t after = runtime.cache.cache_protected_len;
    if (after > before && runtime.kv_active && before < runtime.placed) {
      const std::int64_t end = std::min(after, runtime.placed);
      const std::vector<std::int32_t> moved(runtime.cache.kv.begin() + before,
                                            runtime.cache.kv.begin() + end);
      runtime.lease->write(before, moved);
      worker_->assign_kv_locations(runtime.model_state_slot, before, moved);
    }
  }

  [[nodiscard]] bool in_pending_step(const std::string &rid) const {
    const auto has = [&](const std::vector<ReqPtr> &reqs) {
      return std::any_of(reqs.begin(), reqs.end(),
                         [&](const ReqPtr &req) { return req->rid == rid; });
    };
    return (pending_speculative_ && has(pending_speculative_->step_reqs)) ||
           (pending_decode_ && has(pending_decode_->step_reqs)) ||
           (pending_extend_ && has(pending_extend_->main.reqs)) || is_rider(rid);
  }

  [[nodiscard]] bool is_rider(const std::string &rid) const {
    return std::find(riders_.begin(), riders_.end(), rid) != riders_.end();
  }

  // Whether a request this release finishes becomes a rider: a forward
  // finished it unpredictably (not a known last token or abort), it decodes
  // (not prefill-only), and no launched step carries it already.
  [[nodiscard]] bool rides(const Runtime &runtime) const {
    // A DP speculative round already includes every shard, including idle
    // ones. A finished verify row can only belong to a successor that was
    // actually launched. Scheduling an ordinary decode for it here would
    // enter a different set of collectives from the peer's prefill or verify.
    if (spec_dp_) return false;
    // No-buffer owns only the live state: another forward would overwrite
    // the checkpoint before it can be donated. It requires normal scheduling.
    return !cache_->checkpoints_live_state() && runtime.admitted && runtime.kv_active &&
           finished_by_forward(*runtime.req) &&
           !runtime.last_output_finishes_by_length &&
           runtime.req->max_new_tokens > 0 && !in_pending_step(runtime.req->rid);
  }

  // apply_releases for a forward no launched step follows: the next batch is
  // scheduled before this forward's results are processed, so it still carries
  // requests whose finish could not be predicted by length.
  // They become riders, in the order of `rows` (the forward's batch).
  void apply_forward_releases(std::span<const ResourceRelease> releases,
                              const std::vector<ReqPtr> &rows) {
    std::vector<ResourceRelease> others;
    bool rode = false;
    for (const ResourceRelease &release : releases) {
      const auto found = runtimes_.find(release.rid);
      if (found != runtimes_.end() && rides(found->second)) {
        // release_req cleared the request's KV bookkeeping; the step it
        // rides decodes its newest token, as a running row would.
        found->second.req->kv.kv_committed_len =
            static_cast<std::int64_t>(found->second.token_history.size()) - 1;
        // A finished request's prefix is inserted before its output reaches the
        // client: the rider inserts it now and keeps its lock until the step it
        // rides has launched.
        if (found->second.cacheable)
          cache_unfinished(found->second);
        riders_.push_back(release.rid);
        rider_releases_.push_back(release);
        rode = true;
      } else {
        others.push_back(release);
      }
    }
    if (rode) {
      rider_order_.clear();
      for (const ReqPtr &req : rows)
        rider_order_.push_back(req->rid);
    }
    apply_releases(others);
    // Normal no-buffer result processing must snapshot the current live
    // state before any subsequent forward mutates it.
    if (cache_->checkpoints_live_state()) process_pending_results();
  }

  // The riders leave: their releases not yet applied (all of them unless
  // they rode a launched step), then the ModelRunner ends and erasures
  // deferred while they rode.
  void finish_ride() {
    std::vector<ResourceRelease> releases;
    releases.swap(rider_releases_);
    // A rider's row was counted against admission while it rode, as an
    // unprocessed finished row of the running batch.
    if (!riders_.empty())
      scheduler_->finished_rows_left();
    riders_.clear();
    rider_order_.clear();
    apply_releases(releases);
    apply_deferred();
  }

  // The decode rows of a step the riders ride: `rows` in the scheduler's
  // order, each rider placed before the first row that followed it in the
  // batch that finished it (the running-batch order).
  [[nodiscard]] std::vector<ReqPtr> with_riders(const std::vector<ReqPtr> &rows) const {
    std::unordered_map<std::string, std::size_t> position;
    for (std::size_t index = 0; index < rider_order_.size(); ++index)
      position.emplace(rider_order_[index], index);
    std::vector<ReqPtr> riders;
    for (const std::string &rid : rider_order_)
      if (is_rider(rid))
        riders.push_back(runtimes_.at(rid).req);
    std::vector<ReqPtr> result;
    result.reserve(rows.size() + riders.size());
    std::size_t next = 0;
    for (const ReqPtr &req : rows) {
      if (const auto found = position.find(req->rid); found != position.end())
        while (next < riders.size() && position.at(riders[next]->rid) < found->second)
          result.push_back(riders[next++]);
      result.push_back(req);
    }
    while (next < riders.size())
      result.push_back(riders[next++]);
    return result;
  }

  // Applies the releases and erasures deferred for rows no launched step
  // writes any more.
  void apply_deferred() {
    std::vector<ResourceRelease> releases;
    releases.swap(deferred_releases_);
    apply_releases(releases);
    std::vector<std::string> erasures;
    erasures.swap(deferred_erasures_);
    for (const std::string &rid : erasures) {
      if (in_pending_step(rid))
        deferred_erasures_.push_back(rid);
      else
        runtimes_.erase(rid);
    }
  }

  // PrefillAdder.add_one_req: the request slot and the radix lock of the
  // matched prefix.
  void admit(const ReqPtr &req, EpochMetrics &metrics) {
    Runtime &runtime = runtimes_.at(req->rid);
    if (!runtime.first_scheduled) {
      runtime.first_scheduled = Clock::now();
      if (enable_metrics_)
        metrics_reporter_.observe_queue_time(
            std::chrono::duration<double>(*runtime.first_scheduled - runtime.wait_queue_entry).count());
    }
    if (runtime.admitted)
      return;
    runtime.lease = request_pool_.allocate();
    if (!runtime.lease)
      throw std::runtime_error("request-to-token pool is exhausted");
    // RequestToTokenPool returns rows 1..N and ModelRunner reserves state
    // slot zero for padding: the row is the state slot.
    runtime.model_state_slot = runtime.lease->slot();
    runtime.request_slot = runtime.lease->slot();
    runtime.request_generation = runtime.lease->generation();
    runtime.placed = 0;
    // The request joins the running batch with fresh penalizer rows (a
    // retracted request starts over).
    runtime.penalty_row =
        penalizers_->prepare(runtime.sampling, runtime.min_new_stop_ids);
    // PrefillAdder locked the matched node when it admitted the request (the
    // admit hook).
    if (runtime.cache.last_node && !runtime.cache.lock)
      throw std::logic_error("admitted request does not hold its prefix lock");
    runtime.admitted = true;
    // The first prefix is accounted once and preserved through retraction.
    if (!req->retracted_stain) {
      runtime.cached_tokens = runtime.cache.cached_tokens;
      if (!runtime.cache_breakdown_computed) {
        // The tier breakdown of the cached prefix, on the first chunk.
        const auto tiers = split_cached_prefix_by_tier(
            runtime.cache.cached_tokens, req->materialized_host_hit_len(),
            req->storage_hit_length, req->storage_hit_start, req->host_hit_is_storage);
        runtime.cached_tokens_device = static_cast<std::uint64_t>(tiers.device);
        runtime.cached_tokens_host = static_cast<std::uint64_t>(tiers.host);
        runtime.cached_tokens_storage = static_cast<std::uint64_t>(tiers.storage);
        runtime.cache_breakdown_computed = true;
      }
    }
    metrics.prefix_cache_hits += runtime.cache.cached_tokens > 0 ? 1U : 0U;
    req->kv.req_pool_idx = static_cast<std::size_t>(runtime.model_state_slot);
    req->kv.request_slot_reserved = true;
  }

  // One row's newly allocated KV for ModelRunner's req_to_token.
  struct Placement {
    std::int64_t state_slot = 0;
    std::int64_t start = 0;
    std::vector<std::int32_t> locations;
  };

  // Starts the row's external sequence on the working recurrent slot at the
  // first extend and returns its newly allocated KV (none when every
  // location was already placed).
  std::optional<Placement> stage_placement(const ReqPtr &req,
                                           std::int64_t prefix_length) {
    Runtime &runtime = runtimes_.at(req->rid);
    if (!runtime.kv_active) {
      worker_->begin_external_sequence(runtime.model_state_slot,
                                      runtime.cache.mamba, prefix_length);
      runtime.kv_active = true;
      runtime.recurrent_state_slot = runtime.cache.mamba;
      req->kv.recurrent_pool_idx = static_cast<std::size_t>(runtime.cache.mamba);
      req->kv.recurrent_slot_reserved = true;
    }
    const auto size = static_cast<std::int64_t>(runtime.cache.kv.size());
    if (runtime.placed >= size)
      return std::nullopt;
    Placement placement{
        .state_slot = runtime.model_state_slot,
        .start = runtime.placed,
        .locations = std::vector<std::int32_t>(
            runtime.cache.kv.begin() + runtime.placed, runtime.cache.kv.end()),
    };
    runtime.placed = size;
    return placement;
  }

  // Hands the rows' newly allocated KV to ModelRunner together, as
  // prepare_for_extend / prepare_for_decode write every row of the batch
  // with one req_to_token_pool.write.
  void place(const std::vector<ReqPtr> &reqs,
             std::span<const std::int64_t> prefix_lengths = {}) {
    std::vector<Placement> placements;
    placements.reserve(reqs.size());
    for (std::size_t row = 0; row < reqs.size(); ++row) {
      const std::int64_t prefix = prefix_lengths.empty() ? 0 : prefix_lengths[row];
      if (auto placement = stage_placement(reqs[row], prefix))
        placements.push_back(std::move(*placement));
    }
    if (placements.empty())
      return;
    std::vector<RequestToTokenPool::RowWrite> row_writes;
    std::vector<TpModelWorker::KvLocationWrite> writes;
    writes.reserve(placements.size());
    for (const Placement &placement : placements) {
      writes.push_back({placement.state_slot, placement.start, placement.locations});
      row_writes.push_back({request_pool_.allocation(placement.state_slot),
                            placement.start, placement.locations});
    }
    request_pool_.write(row_writes);
    worker_->assign_kv_locations_batch(writes);
  }

  [[nodiscard]] std::vector<HybridCacheRequest *>
  cache_rows(const std::vector<ReqPtr> &reqs) {
    std::vector<HybridCacheRequest *> rows;
    rows.reserve(reqs.size());
    for (const ReqPtr &req : reqs)
      rows.push_back(&runtimes_.at(req->rid).cache);
    return rows;
  }

  // SWA eviction reads each row's sequence length (prompt + outputs); empty
  // without SWA.
  [[nodiscard]] std::vector<std::int64_t>
  swa_seqlens(const std::vector<ReqPtr> &reqs) const {
    std::vector<std::int64_t> seqlens;
    if (cache_->has_swa()) {
      seqlens.reserve(reqs.size());
      for (const ReqPtr &req : reqs)
        seqlens.push_back(static_cast<std::int64_t>(req->origin_input_ids.size() +
                                                    req->output_ids.size()));
    }
    return seqlens;
  }

  // Decode preparation for one decode step of `reqs`.
  HybridDecodePlan prepare_decode(const std::vector<ReqPtr> &reqs) {
    HybridDecodePlan plan = cache_->prepare_decode(cache_rows(reqs), swa_seqlens(reqs));
    place(reqs);
    sync_kv_mapping();
    return plan;
  }

  // Prepares the KV allocation of one verify step of `reqs`.
  HybridVerifyPlan prepare_verify(const std::vector<ReqPtr> &reqs) {
    HybridVerifyPlan plan = cache_->prepare_verify(
        cache_rows(reqs),
        info_.speculative.alloc_len_per_decode, swa_seqlens(reqs));
    place(reqs);
    sync_kv_mapping();
    return plan;
  }

  // register_mapping: a hybrid sliding-window worker reads the allocator's
  // full-to-SWA mapping on the device. Apply any reset and update only the
  // pages written by the allocator. Both are stream ordered with the launch.
  void sync_kv_mapping() {
    const auto update = cache_->take_mapping_update();
    if (update.reset || !update.pages.empty())
      worker_->sync_kv_mapping(update, cache_->full_to_swa_index_mapping());
  }

  // The track slot of every row at a track boundary after this decode step
  // (-1 for the others), empty when no row is at one.
  [[nodiscard]] static std::vector<std::int64_t>
  decode_track_slots(const HybridDecodePlan &plan) {
    if (std::none_of(plan.track_mask.begin(), plan.track_mask.end(),
                     [](bool tracked) { return tracked; }))
      return {};
    std::vector<std::int64_t> slots;
    for (std::size_t row = 0; row < plan.track_mask.size(); ++row)
      slots.push_back(plan.track_mask[row] ? plan.track_slots[row] : -1);
    return slots;
  }

  // Verify rows' track slots (the step decides on the device which rows
  // cross an interval), empty without the radix tree.
  [[nodiscard]] std::vector<std::int64_t>
  verify_track_slots(const HybridVerifyPlan &plan) const {
    if (!cache_->tracks_checkpoints())
      return {};
    return {plan.track_slots.begin(), plan.track_slots.end()};
  }

  // track_mamba_states after a synchronous decode forward.
  void track_decode_rows(const std::vector<ReqPtr> &reqs,
                         const HybridDecodePlan &plan) {
    for (std::size_t row = 0; row < reqs.size(); ++row)
      if (plan.track_mask[row])
        worker_->copy_recurrent_slot(runtimes_.at(reqs[row]->rid).cache.mamba,
                                    plan.track_slots[row]);
  }

  // Decode result processing for the rows of `batch` (a subset of the
  // step's rows).
  void complete_decode_rows(const std::vector<ReqPtr> &step_reqs,
                            const HybridDecodePlan &plan,
                            const ScheduleBatch &batch) {
    std::vector<HybridCacheRequest *> rows;
    HybridDecodePlan live;
    for (const ReqPtr &req : batch.reqs) {
      const auto row = static_cast<std::size_t>(
          std::find_if(step_reqs.begin(), step_reqs.end(),
                       [&](const ReqPtr &item) { return item->rid == req->rid; }) -
          step_reqs.begin());
      if (row == step_reqs.size())
        throw std::logic_error("decode row was not in the prepared step");
      Runtime &runtime = runtimes_.at(req->rid);
      if (!runtime.admitted)
        continue;
      rows.push_back(&runtime.cache);
      live.out_cache_loc.push_back(plan.out_cache_loc[row]);
      live.seq_lens.push_back(plan.seq_lens[row]);
      live.track_mask.push_back(plan.track_mask[row]);
      live.track_mask_next.push_back(plan.track_mask_next[row]);
      live.track_slots.push_back(plan.track_slots[row]);
      live.track_buffer_indices.push_back(plan.track_buffer_indices[row]);
      live.decode_batch_idx.push_back(plan.decode_batch_idx[row]);
    }
    cache_->complete_decode(rows, live);
  }

  void complete_verify_rows(const std::vector<ReqPtr> &step_reqs,
                            const HybridVerifyPlan &plan,
                            std::vector<SpeculativeModelOutput> &outputs,
                            const std::unordered_map<std::string, GrammarAcceptedTokens> *advanced = nullptr) {
    std::vector<HybridCacheRequest *> rows;
    HybridVerifyPlan live;
    std::vector<std::int64_t> accept_lens;
    for (std::size_t row = 0; row < step_reqs.size(); ++row) {
      Runtime &runtime = runtimes_.at(step_reqs[row]->rid);
      if (!runtime.admitted)
        continue;
      auto &output = outputs[row];
      if (runtime.constraint && !step_reqs[row]->finished()) {
        auto accepted = advanced && advanced->contains(step_reqs[row]->rid)
            ? advanced->at(step_reqs[row]->rid)
            : accept_grammar_tokens(runtime.constraint.get(), output.token_ids);
        output.token_ids = std::move(accepted.tokens);
        output.grammar_error = std::move(accepted.error);
        output.grammar_advanced = true;
      }
      rows.push_back(&runtime.cache);
      live.out_cache_loc.push_back(plan.out_cache_loc[row]);
      live.seq_lens.push_back(plan.seq_lens[row]);
      live.track_slots.push_back(plan.track_slots[row]);
      accept_lens.push_back(output.grammar_advanced
          ? std::min(output.committed_tokens, static_cast<std::int64_t>(output.token_ids.size()))
          : output.committed_tokens);
    }
    cache_->complete_verify(rows, live, accept_lens);
  }

  // The penalizer feed of decode preparation: one output token per decode row,
  // as the request stands when this batch is prepared, before the previous
  // batch's results are processed. A request that produced a token in the
  // previous epoch feeds the one before it; one without output feeds its last
  // prompt token.
  void cumulate_penalty_output_tokens(std::span<const ReqPtr> decode_reqs) {
    std::vector<std::int64_t> rows, tokens;
    for (const ReqPtr &req : decode_reqs) {
      const Runtime &runtime = runtimes_.at(req->rid);
      if (runtime.penalty_row < 0)
        continue;
      std::size_t visible = req->output_ids.size();
      if (!schedule_.disable_overlap_schedule && has_epoch_ &&
          runtime.last_token_epoch + 1 == last_epoch_)
        visible = std::min(visible, runtime.outputs_before_last_token);
      rows.push_back(runtime.penalty_row);
      tokens.push_back(visible > 0 ? static_cast<std::int64_t>(req->output_ids[visible - 1])
                                   : static_cast<std::int64_t>(req->origin_input_ids.back()));
    }
    penalizers_->cumulate_output_tokens(rows, tokens);
  }

  // Samples `reqs` from their fp32 next-token logits with the shared Sampler,
  // one row per request. keeps_token[i] is false for a row whose token is
  // dropped (a middle chunk, a prefill-only request), which takes no grammar
  // mask.
  std::unique_ptr<Sampler::Pending> launch_sample(const std::vector<ReqPtr> &reqs, at::Tensor &logits,
                                   const std::vector<bool> &keeps_token) {
    std::vector<SamplingRow> rows;
    rows.reserve(reqs.size());
    for (std::size_t row = 0; row < reqs.size(); ++row) {
      Runtime &runtime = runtimes_.at(reqs[row]->rid);
      SamplingRow sampling_row{&runtime.sampling, runtime.penalty_row,
                               keeps_token[row] ? runtime.constraint.get() : nullptr};
      // The position of the request's last input token: seq_lens - 1 in
      // prefill, forward_batch.positions in decode.
      sampling_row.position = reqs[row]->sequence_length() - 1;
      sampling_row.sampling_seed = reqs[row]->sampling_seed;
      rows.push_back(sampling_row);
    }
    const SamplingBatchInfo info(rows, info_.vocab_size, device_, penalizers_.get(),
                                 deterministic_inference_);
    return worker_->launch_sample(logits, info);
  }

  // The wire logprob entry of a sampled token.
  static scheduler_ipc::BatchTokenIDOutput::TokenLogprob
  token_logprob(const SampledToken &sampled) {
    scheduler_ipc::BatchTokenIDOutput::TokenLogprob entry;
    entry.token_id = sampled.token_id;
    entry.logprob = *sampled.logprob;
    for (const auto &[token, value] : sampled.top_logprobs) {
      entry.top_token_ids.push_back(token);
      entry.top_logprobs.push_back(value);
    }
    return entry;
  }

  // update_finish_state for the request's newest `new_tokens` outputs, the
  // end of token_history (the scheduler's output_ids do not hold them yet).
  std::optional<FinishDecision> finish_decision(Runtime &runtime,
                                                std::size_t new_tokens) const {
    runtime.last_output_finishes_by_length = runtime.req->next_output_finishes_by_length();
    const auto output = std::span<const std::uint32_t>(runtime.token_history)
                            .last(runtime.req->output_ids.size() + new_tokens);
    TailDetokenizer detokenize;
    if (!runtime.stop.stop_strs.empty() || !runtime.stop.stop_regex.empty())
      detokenize = [this](const std::vector<std::uint32_t> &ids) {
        return tokenizer_.decode(ids, false);
      };
    // A terminated grammar finishes the request on its last token
    // (FINISH_MATCHED_TOKEN); the Sampler has advanced the grammar.
    try {
      return update_finish_state(runtime.stop, output,
                               static_cast<std::int64_t>(new_tokens),
                               runtime.constraint && runtime.constraint->terminated(),
                               detokenize);
    } catch (const std::invalid_argument& error) {
      return FinishDecision{FinishMatch{FinishMatch::Kind::kAbort, std::nullopt,
          std::string("invalid stop_regex: ") + error.what(), 0},
          static_cast<std::int64_t>(output.size()), std::nullopt};
    }
  }

  // The stop finish of a decision; the scheduler applies the length finish.
  static std::optional<FinishReason>
  stop_finish(const std::optional<FinishDecision> &decision) {
    if (!decision || decision->reason.kind == FinishMatch::Kind::kLength)
      return std::nullopt;
    if (decision->reason.kind == FinishMatch::Kind::kAbort)
      return FinishReason{FinishReason::Kind::kAbort, decision->reason.matched_str,
                          std::nullopt, 400, "BadRequestError"};
    if (decision->reason.kind == FinishMatch::Kind::kMatchedStr)
      return FinishReason{FinishReason::Kind::kStop, "stop string reached",
                          decision->reason.matched_str};
    return FinishReason{FinishReason::Kind::kStop, "stop token reached"};
  }

  std::optional<FinishReason> stop_reason(Runtime &runtime) const {
    return stop_finish(finish_decision(runtime, 1));
  }

  // Each prefill row's chunk logprobs, and at its last chunk the prompt
  // logprobs from logprob_start_len ([None] + logprobs[:-1] over
  // origin_input_ids[start:], ids past the vocabulary shown as 0). A retracted
  // request keeps the ones it computed.
  void add_input_logprobs(const ScheduleBatch &batch, const ScheduleBatch &translated,
                          const LogitsProcessorOutput &output) {
    // A batch whose rows want no prompt logprob (output logprobs only)
    // returns none.
    const bool computed = !output.input_token_logprobs.empty();
    if (computed && (output.input_token_logprobs.size() != batch.reqs.size() ||
                     output.input_top_logprobs.size() != batch.reqs.size()))
      throw std::logic_error("prompt logprob rows do not match the extend batch");
    for (std::size_t row = 0; row < batch.reqs.size(); ++row) {
      const std::int64_t wanted = (*translated.extend_seq_lens)[row] -
                                  (*translated.extend_logprob_start_lens)[row];
      if (!computed && wanted > 0)
        throw std::logic_error("the model returned no prompt logprobs for an extend batch");
      const ReqPtr &req = batch.reqs[row];
      const bool prefill = batch.forward_mode == ForwardMode::EXTEND ||
                           row < batch.num_prefill_reqs;
      Runtime &runtime = runtimes_.at(req->rid);
      if (!prefill || !runtime.sampling.return_logprobs || runtime.input_logprobs)
        continue;
      if (computed) {
        const auto &chunk = output.input_token_logprobs[row];
        runtime.input_token_logprobs.insert(runtime.input_token_logprobs.end(), chunk.begin(),
                                            chunk.end());
        if (runtime.sampling.top_logprobs > 0)
          for (const auto &top : output.input_top_logprobs[row])
            runtime.input_top_logprobs.push_back(top);
      }
      if (batch.prefix_lens[row] + batch.extend_lens[row] != req->sequence_length())
        continue;
      const auto &origin = req->origin_input_ids;
      const auto start = static_cast<std::size_t>(runtime.logprob_start);
      if (runtime.input_token_logprobs.size() != origin.size() - start ||
          (runtime.sampling.top_logprobs > 0 &&
           runtime.input_top_logprobs.size() != origin.size() - start))
        throw std::logic_error("prompt logprobs do not cover origin_input_ids[start:]");
      std::vector<scheduler_ipc::BatchTokenIDOutput::InputTokenLogprob> entries;
      entries.reserve(origin.size() - start);
      for (std::size_t i = start, n = 0; i < origin.size(); ++i, ++n) {
        scheduler_ipc::BatchTokenIDOutput::InputTokenLogprob entry;
        entry.token_id = origin[i] < info_.vocab_size - 1 ? static_cast<std::uint32_t>(origin[i]) : 0;
        if (n > 0) {
          entry.logprob = runtime.input_token_logprobs[n - 1];
          if (runtime.sampling.top_logprobs > 0)
            for (const auto &[token, value] : runtime.input_top_logprobs[n - 1]) {
              entry.top_token_ids.push_back(token);
              entry.top_logprobs.push_back(value);
            }
        }
        entries.push_back(std::move(entry));
      }
      runtime.input_logprobs = std::move(entries);
      runtime.input_token_logprobs.clear();
      runtime.input_top_logprobs.clear();
    }
  }

  std::optional<scheduler_ipc::BatchTokenIDOutput>
  make_wire_output(const SchedulerOutputBatch &output, std::uint64_t epoch,
                   const std::string &digest) {
    std::vector<scheduler_ipc::RequestMetrics> metrics_rows;
    std::vector<std::vector<scheduler_ipc::BatchTokenIDOutput::TokenLogprob>>
        logprob_rows;
    std::vector<std::vector<scheduler_ipc::BatchTokenIDOutput::InputTokenLogprob>>
        input_logprob_rows(output.events.size());
    bool any_input_logprobs = false;
    metrics_rows.reserve(output.events.size());
    logprob_rows.reserve(output.events.size());
    for (const TokenOutputEvent &event : output.events) {
      scheduler_ipc::RequestMetrics metrics;
      const auto found = runtimes_.find(event.rid);
      // The prompt logprobs ride the first output after they are computed.
      if (found != runtimes_.end() && found->second.input_logprobs &&
          !found->second.input_logprob_sent) {
        input_logprob_rows[metrics_rows.size()] = *found->second.input_logprobs;
        found->second.input_logprob_sent = true;
        any_input_logprobs = true;
      }
      if (found != runtimes_.end()) {
        const Runtime &runtime = found->second;
        metrics.retraction_count = runtime.req->retraction_count;
        metrics.prompt_tokens = runtime.req->origin_input_ids.size();
        metrics.completion_tokens = runtime.req->output_ids.size();
        metrics.cached_tokens = std::min<std::uint64_t>(
            static_cast<std::uint64_t>(runtime.cached_tokens),
            metrics.prompt_tokens);
        metrics.cached_tokens_device = runtime.cached_tokens_device;
        metrics.cached_tokens_host = runtime.cached_tokens_host;
        metrics.cached_tokens_storage = runtime.cached_tokens_storage;
        metrics.storage_backend = hicache_storage_backend_type_;
        const auto now = Clock::now();
        metrics.makespan_seconds = std::max(
            0.0, std::chrono::duration<double>(now - runtime.arrival).count());
        if (runtime.first_scheduled) {
          metrics.queue_seconds = std::clamp(
              std::chrono::duration<double>(*runtime.first_scheduled -
                                            runtime.arrival)
                  .count(),
              0.0, metrics.makespan_seconds);
        }
        metrics.prefill_seconds = std::max(0.0, runtime.prefill_seconds);
        metrics.decode_seconds = std::max(0.0, runtime.decode_seconds);
        const double raw_ttft =
            runtime.first_token
                ? std::chrono::duration<double>(*runtime.first_token -
                                                runtime.arrival)
                      .count()
                : metrics.queue_seconds + metrics.prefill_seconds;
        metrics.ttft_seconds =
            std::clamp(raw_ttft, metrics.queue_seconds, metrics.makespan_seconds);
        // Ownership is reported once the request holds both its request row
        // and its recurrent slot (taken at its first extend); a request that
        // fails between admission and placement reports none, so the failure
        // reaches the client instead of tripping the wire validation.
        metrics.spec_verify_ct = runtime.spec_verify_ct;
        metrics.spec_num_correct_drafts = runtime.spec_num_correct_drafts;
        metrics.spec_num_proposed_drafts =
            runtime.spec_verify_ct * spec_draft_tokens_per_round();
        metrics.spec_correct_drafts_histogram = runtime.spec_correct_drafts_histogram;
        if (runtime.request_slot >= 0 && runtime.recurrent_state_slot >= 0) {
          metrics.request_slot = runtime.request_slot;
          metrics.request_generation = runtime.request_generation;
          metrics.recurrent_state_slot = runtime.recurrent_state_slot;
        }
      }
      metrics_rows.push_back(metrics);
      std::vector<scheduler_ipc::BatchTokenIDOutput::TokenLogprob> row;
      if (found != runtimes_.end() && !event.token_ids.empty()) {
        const auto &all = found->second.logprobs;
        if (!all.empty()) {
          if (all.size() < event.token_ids.size())
            throw std::logic_error("logprob output is shorter than token output");
          row.assign(all.end() - static_cast<std::ptrdiff_t>(event.token_ids.size()),
                     all.end());
        }
      }
      logprob_rows.push_back(std::move(row));
    }
    std::optional<scheduler_ipc::BatchTokenIDOutput> wire =
        make_batch_token_output(output, metrics_rows, logprob_rows, epoch, digest);
    if (wire && any_input_logprobs) {
      wire->input_logprobs = std::move(input_logprob_rows);
      scheduler_ipc::validate(*wire);
    }
    return wire;
  }

  BatchRowResultState result_state(std::string_view rid) const {
    const auto found = runtimes_.find(std::string(rid));
    if (found == runtimes_.end()) {
      throw std::logic_error("result event lost its per-request runtime state");
    }
    const Runtime &runtime = found->second;
    const std::int64_t committed =
        runtime.kv_active ? worker_->kv_sequence_length(runtime.model_state_slot)
                          : runtime.req->kv.kv_committed_len;
    return {std::string(rid), committed};
  }

  std::vector<BatchRowResultState>
  result_states(const SchedulerOutputBatch &output,
                const ScheduleBatch *completed_batch = nullptr) const {
    std::vector<BatchRowResultState> states;
    states.reserve(output.events.size() +
                   (completed_batch ? completed_batch->reqs.size() : 0));
    if (completed_batch) {
      for (const ReqPtr &req : completed_batch->reqs) {
        states.push_back(result_state(req->rid));
      }
    }
    for (const TokenOutputEvent &event : output.events) {
      const bool already_present = std::any_of(
          states.begin(), states.end(), [&](const BatchRowResultState &state) {
            return state.rid == event.rid;
          });
      if (!already_present)
        states.push_back(result_state(event.rid));
    }
    return states;
  }

  // Plan digests exist only for the rank consensus checker
  // (SGLANG_ENABLE_RANK_CONSENSUS_CHECKER); without it the wire carries none.
  static bool consensus_digests() noexcept {
    return rank_consensus_checker::enabled();
  }

  DecodeGraphPlan current_graph_state() const {
    DecodeGraphPlan result;
    const DecodeGraphState state = worker_->decode_cuda_graph_state();
    result.graph_generation = state.generation;
    result.captured_graphs = state.captured_graphs;
    return result;
  }

  void erase_terminal(const SchedulerOutputBatch &output) {
    for (const TokenOutputEvent &event : output.events) {
      if (!event.finished_reason)
        continue;
      if (in_pending_step(event.rid))
        deferred_erasures_.push_back(event.rid);
      else
        runtimes_.erase(event.rid);
    }
  }

  // A last prefill chunk's draft extend, run once its token is sampled.
  struct PendingDraftExtend {
    std::int64_t start = 0;
    at::Tensor token_ids;
    at::Tensor positions;
    at::Tensor hidden_states;
    at::Tensor tail_token;
    bool seed = false;
    at::Tensor input_embeds;
    at::Tensor mrope_positions;
  };

  // A launched batch's result processing (process_batch_result): sampling
  // its logits, collecting the tokens and completing the scheduler batch.
  // An extend batch completes in the next epoch (pending_extend_), as
  // event_loop_overlap processes it after launching the next batch; the
  // previous batch's ready results return in the epoch that launches it.
  // Other synchronous batches complete in the epoch that launched them.
  struct BatchCompletion {
    ScheduleBatch main;
    ScheduleBatch original;
    std::size_t prefill_rows = 0;
    std::vector<ReqPtr> decode_reqs;
    std::vector<ReqPtr> step_decode_reqs;
    bool speculative_batch = false;
    HybridDecodePlan decode_plan;
    std::unordered_map<std::string, at::Tensor> logits_by_request;
    std::optional<at::Tensor> direct_batch_logits;
    std::vector<std::string> direct_batch_rids;
    std::unordered_map<std::string, SpeculativeModelOutput> speculative_decodes;
    std::unordered_map<std::string, PendingDraftExtend> draft_extends;
    std::unordered_map<std::string, SampledToken> stepped_tokens;
    std::unordered_map<std::string, DecodeResult> round_results;
    std::uint64_t launch_epoch = 0;
    Clock::time_point model_begin;
    StepCounterBatch step_stats;
    std::int64_t spec_generated_tokens = 0;
    bool sample_launched = false;
    std::vector<ReqPtr> sample_reqs;
    std::unique_ptr<Sampler::Pending> sample;
  };

  // Whether an extend or mixed batch may be launched before the ready
  // results of the previous decode are returned (event_loop_overlap overlaps
  // every batch unless is_disable_overlap_for_batch:
  // SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP defaults off, and host-draft
  // grammar sync applies to no supported algorithm). Speculation and mixed
  // chunk do not opt out.
  [[nodiscard]] bool overlaps_extend_launch() const {
    return !schedule_.disable_overlap_schedule;
  }

  // Whether a launched extend or mixed batch returns tokens: a decode row, or
  // a prefill row whose chunk ends its prompt.
  [[nodiscard]] static bool returns_prefill_tokens(const ScheduleBatch &batch) {
    if (batch.reqs.size() > batch.num_prefill_reqs) return true;
    for (std::size_t row = 0; row < batch.num_prefill_reqs; ++row)
      if (batch.prefix_lens.at(row) + batch.extend_lens.at(row) >=
          batch.reqs[row]->sequence_length())
        return true;
    return false;
  }

  // resolve_forward_inputs: a final prefill's sampled device token is the
  // first decode input. Keep its pinned host view alive for model bookkeeping
  // at collection; do not read it while preparing or launching the decode.
  std::optional<DecodeInput> prefill_decode_input(const ScheduleBatch &batch) const {
    if (!pending_extend_ || !pending_extend_->sample ||
        !worker_->supports_device_decode_input() || info_.speculative_enabled() ||
        batch.forward_mode != ForwardMode::DECODE || batch.reqs.empty() ||
        static_cast<std::int64_t>(batch.reqs.size()) > worker_->max_decode_step_batch() ||
        // Under DP the synchronized vote selects graph or eager after launch.
        (dp_attn_ ? !dp_overlap_decode_
                  : decode_graph_plan(cuda_graph_enabled_, worker_->decode_cuda_graph_state(),
                                      batch, views_for(batch)).execution_kind ==
                        DecodeGraphExecutionKind::Eager))
      return std::nullopt;
    DecodeInput input;
    std::vector<at::Tensor> tokens;
    const auto &pending = *pending_extend_;
    for (const auto &req : batch.reqs) {
      if (req->remaining_new_tokens() <= 0 || runtimes_.at(req->rid).speculative_ready)
        return std::nullopt;
      const auto sampled = std::find(pending.sample_reqs.begin(),
                                     pending.sample_reqs.end(), req);
      if (sampled != pending.sample_reqs.end()) {
        const auto row = sampled - pending.sample_reqs.begin();
        tokens.push_back(pending.sample->token_ids.narrow(0, row, 1));
        input.host_token_ids.push_back(pending.sample->host_ids.narrow(0, row, 1));
      } else {
        if (req->output_ids.empty()) return std::nullopt;
        const auto token = static_cast<std::int64_t>(req->output_ids.back());
        tokens.push_back(at::full({1}, token, pending.sample->token_ids.options()));
        input.host_token_ids.push_back(at::tensor({token}, at::kLong));
      }
    }
    input.token_ids = at::cat(tokens);
    return input;
  }

  std::unique_ptr<SamplingBatchInfo>
  step_sampling_info(const std::vector<ReqPtr> &rows) {
    // A verify step uses the same host-visible Req token as a decode step.
    // Speculative collection already follows its next
    // launch; the legacy round path's extra history lag would delay it twice.
    cumulate_penalty_output_tokens(rows);
    std::vector<SamplingRow> sampling_rows;
    for (const auto &req : rows) {
      auto &runtime = runtimes_.at(req->rid);
      SamplingRow row{&runtime.sampling, runtime.penalty_row,
                      req->finished() ? nullptr : runtime.constraint.get()};
      row.position = req->kv.kv_committed_len;
      row.sampling_seed = req->sampling_seed;
      sampling_rows.push_back(row);
    }
    return std::make_unique<SamplingBatchInfo>(sampling_rows, info_.vocab_size,
        device_, penalizers_.get(), deterministic_inference_);
  }

  // Phase one of result processing advances only the grammar, once. Host KV,
  // stop decisions and releases wait until after the next step launches.
  void advance_pending_speculative_grammar() {
    if (!pending_speculative_) return;
    auto &pending = *pending_speculative_;
    const bool needed = std::any_of(pending.batch.reqs.begin(), pending.batch.reqs.end(),
        [this, &pending](const auto &req) {
          return runtimes_.at(req->rid).constraint && !pending.grammar_tokens.contains(req->rid);
        });
    if (!needed) return;
    const auto outputs = worker_->peek_speculative_step(pending.step,
                                                       collect_requests(pending.step_reqs));
    for (std::size_t row = 0; row < pending.step_reqs.size(); ++row) {
      const auto &req = pending.step_reqs[row];
      auto &runtime = runtimes_.at(req->rid);
      if (!runtime.constraint || req->finished() || pending.grammar_tokens.contains(req->rid)) continue;
      pending.grammar_tokens.emplace(req->rid,
          accept_grammar_tokens(runtime.constraint.get(), outputs[row].token_ids));
    }
  }

  std::optional<SpeculativeStep>
  launch_speculative(const ScheduleBatch &batch, const HybridVerifyPlan &plan) {
    const auto& rows = batch.reqs;
    worker_->set_hicache_consumer(batch.hicache_consumer_index);
    auto sampling = step_sampling_info(rows);
    std::function<void()> barrier;
    if (sampling && std::any_of(sampling->grammars.begin(), sampling->grammars.end(),
                                [](auto *g) { return g != nullptr; }))
      barrier = [this] { advance_pending_speculative_grammar(); };
    if (worker_->needs_speculative_request_context()) {
      std::vector<SpeculativeRequestView> requests;
      requests.reserve(rows.size());
      for (const auto& req : rows) {
        const auto contains = [&](const auto& queued) {
          return std::find(queued.begin(), queued.end(), req) != queued.end();
        };
        const auto inflight = 1 +
            static_cast<std::size_t>(pending_speculative_ && contains(pending_speculative_->step_reqs)) +
            static_cast<std::size_t>(pending_decode_ && contains(pending_decode_->step_reqs)) +
            static_cast<std::size_t>(pending_extend_ && contains(pending_extend_->main.reqs));
        requests.push_back(speculative_request_view(*req,
            runtimes_.at(req->rid).model_state_slot, inflight));
      }
      return worker_->launch_speculative_batch(requests, speculative_num_draft_tokens_,
          verify_track_slots(plan), cache_->config().track_interval, sampling.get(), barrier);
    }
    return worker_->launch_speculative_step(state_slots_of(rows), speculative_num_draft_tokens_,
        verify_track_slots(plan), cache_->config().track_interval, sampling.get(), barrier);
  }

  [[nodiscard]] bool speculative_eligible(const ReqPtr &req) const {
    // Whole rounds speculate for every decode row.
    if (rounds_)
      return req->remaining_new_tokens() > 0 &&
             req->kv.kv_committed_len + info_.speculative.alloc_len_per_decode <=
                 max_sequence_length_;
    const Runtime &runtime = runtimes_.at(req->rid);
    // Verify even when fewer tokens remain than the draft width; the acceptance
    // bounds what is emitted.
    return runtime.speculative_ready && req->remaining_new_tokens() > 0;
  }

  [[nodiscard]] std::vector<std::int64_t>
  state_slots_of(const std::vector<ReqPtr> &reqs) const {
    std::vector<std::int64_t> slots;
    slots.reserve(reqs.size());
    for (const ReqPtr &req : reqs)
      slots.push_back(runtimes_.at(req->rid).model_state_slot);
    return slots;
  }

  // Host state for collecting a step: each row as the scheduler has it after
  // the previous collection. A row that has finished since (it rode in the step
  // as a request finished during overlap) is collected with no budget and its
  // output is dropped.
  [[nodiscard]] std::vector<SpeculativeDecodeRequest>
  collect_requests(const std::vector<ReqPtr> &reqs) const {
    std::vector<SpeculativeDecodeRequest> requests;
    requests.reserve(reqs.size());
    for (const ReqPtr &req : reqs) {
      const Runtime &runtime = runtimes_.at(req->rid);
      SpeculativeDecodeRequest request{
          .state_slot = runtime.model_state_slot,
          .current_position = req->kv.kv_committed_len};
      // A retracted row can still ride a launched step after its scheduler
      // KV ledger was reset. Drain it without emitting or re-advancing its
      // grammar; its ModelRunner slot stays alive until deferred release.
      if (runtime.admitted && !req->finished()) {
        request.remaining_generation_tokens =
            static_cast<std::size_t>(req->remaining_new_tokens());
        request.stop_token_ids =
            runtime.sampling.stopping_token_ids(eos_token_ids_);
        request.ignore_eos = runtime.sampling.ignore_eos;
        request.generated_tokens_before = req->output_ids.size();
        request.min_new_tokens = runtime.sampling.min_new_tokens;
      }
      requests.push_back(std::move(request));
    }
    return requests;
  }

  // The scheduler result of one speculative row; updates the runtime.
  // One whole EAGLE round of `rows` (draft, verify, sampling and draft extend
  // in the worker), riders riding as zombie rows, and the decode result of
  // every other row.
  std::unordered_map<std::string, DecodeResult>
  run_round(const std::vector<ReqPtr> &rows, const HybridVerifyPlan &plan,
            EpochMetrics &metrics) {
    // cumulate_penalty_output_tokens when the round is prepared: one token per
    // round, the newest output processed at that point (up to the round before
    // the last; the last prompt token before any). Verify sampling applies the
    // penalties, logit_bias and grammars to the verify logits.
    std::vector<std::int64_t> penalty_rows, penalty_tokens;
    std::vector<SamplingRow> sampling_rows;
    std::vector<SpeculativeRoundRow> round_rows;
    for (const ReqPtr &req : rows) {
      Runtime &runtime = runtimes_.at(req->rid);
      const bool rider = is_rider(req->rid);
      if (runtime.spec_rounds == 0)
        runtime.spec_end_last = req->output_ids.size();
      if (runtime.penalty_row >= 0) {
        penalty_rows.push_back(runtime.penalty_row);
        penalty_tokens.push_back(
            runtime.spec_rounds == 0 || runtime.spec_end_before_last == 0
                ? req->origin_input_ids.back()
                : req->output_ids[runtime.spec_end_before_last - 1]);
      }
      SamplingRow sampling_row{&runtime.sampling, runtime.penalty_row,
                               rider ? nullptr : runtime.constraint.get()};
      sampling_row.position = req->kv.kv_committed_len;
      sampling_row.sampling_seed = req->sampling_seed;
      sampling_rows.push_back(sampling_row);
      const std::size_t row = round_rows.size();
      round_rows.push_back({runtime.model_state_slot, plan.seq_lens[row],
                            req->output_ids.empty() ? req->origin_input_ids.back()
                                                    : req->output_ids.back(),
                            plan.track_slots[row], rider});
    }
    penalizers_->cumulate_output_tokens(penalty_rows, penalty_tokens);
    const SamplingBatchInfo sampling(sampling_rows, info_.vocab_size, device_,
                                     penalizers_.get(), deterministic_inference_);
    const SpeculativeRoundOutput round = worker_->speculative_round(
        round_rows, sampling,
        cache_->tracks_checkpoints() ? cache_->config().track_interval : 0);
    // event_loop_overlap processes the previous batch's results once this
    // round is launched, before the round's own results move the requests'
    // recurrent tracking: a completed prompt's cache_unfinished_req inserts
    // the checkpoint its prefill tracked.
    process_pending_results();
    if (round.predict.scalar_type() != at::kInt ||
        round.accept_index.scalar_type() != at::kInt ||
        round.accept_lens.scalar_type() != at::kInt ||
        !round.predict.device().is_cpu() ||
        !round.accept_index.device().is_cpu() ||
        !round.accept_lens.device().is_cpu() ||
        !round.predict.is_contiguous() ||
        !round.accept_index.is_contiguous() ||
        !round.accept_lens.is_contiguous()) {
      throw std::logic_error(
          "speculative round host results have an unexpected layout");
    }
    const auto *predict = round.predict.const_data_ptr<std::int32_t>();
    const auto *accept_index =
        round.accept_index.const_data_ptr<std::int32_t>();
    const auto *accept_lens =
        round.accept_lens.const_data_ptr<std::int32_t>();
    const std::int64_t accept_width = round.accept_index.size(1);
    std::vector<std::int64_t> accepted(rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row)
      accepted[row] = accept_lens[row];

    // Grammar acceptance runs before committing the verified run. Only its
    // retained prefix owns KV; a rejected token aborts this request without
    // discarding the other rows' results.
    std::vector<std::vector<std::uint32_t>> retained(rows.size());
    std::vector<std::optional<std::string>> grammar_errors(rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row) {
      if (is_rider(rows[row]->rid)) continue;
      Runtime& runtime = runtimes_.at(rows[row]->rid);
      std::vector<std::uint32_t> tokens;
      tokens.reserve(static_cast<std::size_t>(accepted[row]));
      for (std::int64_t index = 0; index < accepted[row]; ++index) {
        const auto token = static_cast<std::uint32_t>(predict[
            accept_index[static_cast<std::int64_t>(row) * accept_width + index]]);
        tokens.push_back(token);
      }
      auto result = accept_grammar_tokens(runtime.constraint.get(), std::move(tokens));
      retained[row] = std::move(result.tokens);
      grammar_errors[row] = std::move(result.error);
    }

    // The verify's KV commit for the rows still running; the rejected draft
    // positions give their KV slots back.
    std::vector<HybridCacheRequest *> live;
    HybridVerifyPlan live_plan;
    std::vector<std::int64_t> live_accept;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      if (is_rider(rows[row]->rid))
        continue;
      live.push_back(&runtimes_.at(rows[row]->rid).cache);
      live_plan.out_cache_loc.push_back(plan.out_cache_loc[row]);
      live_plan.seq_lens.push_back(plan.seq_lens[row]);
      live_plan.track_slots.push_back(plan.track_slots[row]);
      live_accept.push_back(static_cast<std::int64_t>(retained[row].size()));
    }
    cache_->complete_verify(live, live_plan, live_accept);
    for (const ReqPtr &req : rows) {
      if (is_rider(req->rid))
        continue;
      Runtime &runtime = runtimes_.at(req->rid);
      const auto size = static_cast<std::int64_t>(runtime.cache.kv.size());
      if (runtime.placed > size) {
        worker_->truncate_kv_sequence(runtime.model_state_slot, size);
        runtime.placed = size;
      }
    }

    std::unordered_map<std::string, DecodeResult> results;
    for (std::size_t row = 0; row < rows.size(); ++row) {
      const ReqPtr &req = rows[row];
      Runtime &runtime = runtimes_.at(req->rid);
      std::size_t kept = 0;
      if (!is_rider(req->rid)) {
        // process_batch_result_decode: one verify round and its correct
        // drafts, and update_spec_metrics' counts for the decode log.
        const std::int64_t correct_drafts = accepted[row] - 1;
        ++runtime.spec_verify_ct;
        runtime.spec_num_correct_drafts += correct_drafts;
        if (static_cast<std::int64_t>(runtime.spec_correct_drafts_histogram.size()) <=
            correct_drafts)
          runtime.spec_correct_drafts_histogram.resize(
              static_cast<std::size_t>(correct_drafts + 1), 0);
        ++runtime.spec_correct_drafts_histogram[static_cast<std::size_t>(correct_drafts)];
        spec_log_accept_tokens_ += accepted[row];
        spec_log_correct_drafts_ += correct_drafts;
        ++spec_log_forward_ct_;
        // Grammar acceptance: the grammar advances over the accepted tokens and
        // stops at the one that terminates it; update_finish_state then ends
        // the chain at its finished_len, a stop's or the length budget's (whose
        // finish the scheduler applies).
        const auto r = static_cast<std::int64_t>(row);
        std::vector<std::uint32_t> tokens = std::move(retained[row]);
        if (!runtime.first_token)
          runtime.first_token = Clock::now();
        runtime.token_history.insert(runtime.token_history.end(), tokens.begin(),
                                     tokens.end());
        const auto decision = grammar_errors[row]
            ? std::optional<FinishDecision>{}
            : finish_decision(runtime, tokens.size());
        const std::optional<FinishReason> finish = grammar_errors[row]
            ? std::optional<FinishReason>{grammar_accept_finish(*grammar_errors[row])}
            : stop_finish(decision);
        kept = tokens.size();
        if (decision) {
          kept = static_cast<std::size_t>(decision->finished_len) - req->output_ids.size();
          runtime.token_history.resize(runtime.token_history.size() - (tokens.size() - kept));
        }
        for (std::size_t index = 0; runtime.sampling.return_logprobs && index < kept; ++index) {
          const auto i = static_cast<std::int64_t>(index);
          scheduler_ipc::BatchTokenIDOutput::TokenLogprob entry;
          entry.token_id = tokens[index];
          entry.logprob = round.logprobs[r][i].item<float>();
          for (std::uint32_t k = 0; k < runtime.sampling.top_logprobs; ++k) {
            entry.top_token_ids.push_back(static_cast<std::uint32_t>(
                round.top_indices[r][i][k].item<std::int64_t>()));
            entry.top_logprobs.push_back(round.top_values[r][i][k].item<float>());
          }
          runtime.logprobs.push_back(std::move(entry));
        }
        std::vector<SchedulerTokenId> emitted(tokens.begin(),
                                              tokens.begin() + static_cast<std::ptrdiff_t>(kept));
        metrics.model_input_tokens += static_cast<std::int64_t>(kept);
        metrics.timed_decode_tokens += kept;
        if (rows.size() >= 2)
          metrics.decode_tokens_batch_ge_2 += kept;
        DecodeResult decoded{req->rid, std::nullopt, finish,
                             static_cast<std::uint64_t>(kept), std::move(emitted)};
        decoded.committed_tokens = static_cast<std::int64_t>(kept);
        results.emplace(req->rid, std::move(decoded));
      }
      ++runtime.spec_rounds;
      runtime.spec_end_before_last = runtime.spec_end_last;
      runtime.spec_end_last = req->output_ids.size() + kept;
    }
    return results;
  }

  DecodeResult speculative_result(const ReqPtr &req,
                                  const SpeculativeModelOutput &raw_output,
                                  std::size_t batch_size,
                                  EpochMetrics &metrics,
                                  const GrammarAcceptedTokens *advanced = nullptr) {
    Runtime &runtime = runtimes_.at(req->rid);
    auto output = raw_output;
    GrammarAcceptedTokens grammar = output.grammar_advanced
        ? GrammarAcceptedTokens{output.token_ids, output.grammar_error}
        : advanced ? *advanced : accept_grammar_tokens(runtime.constraint.get(), output.token_ids);
    output.token_ids = std::move(grammar.tokens);
    if (output.draft_disabled)
      runtime.speculative_ready = false;
    if (std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr) {
      std::ostringstream line;
      line << "speculative_decode rid=" << req->rid
           << " batch=" << batch_size
           << " emitted=" << output.token_ids.size()
           << " accepted=" << output.accepted_draft_tokens
           << " fallback=" << (output.used_fallback ? 1 : 0)
           << " disabled=" << (output.draft_disabled ? 1 : 0) << '\n';
      write_trace(line.str());
    }
    if (output.token_ids.empty() && !grammar.error) {
      // The step could not reserve KV: pause and readmit the request.
      DecodeResult result{req->rid};
      result.retracted = true;
      return result;
    }
    // process_batch_result_decode: one verify round and its correct drafts
    // (before any stop truncation), and update_spec_metrics' counts for the
    // decode log.
    const std::int64_t correct_drafts =
        output.committed_tokens > 0 ? output.committed_tokens - 1
                                    : static_cast<std::int64_t>(output.accepted_draft_tokens);
    ++runtime.spec_verify_ct;
    runtime.spec_num_correct_drafts += correct_drafts;
    if (static_cast<std::int64_t>(runtime.spec_correct_drafts_histogram.size()) <= correct_drafts)
      runtime.spec_correct_drafts_histogram.resize(static_cast<std::size_t>(correct_drafts + 1), 0);
    ++runtime.spec_correct_drafts_histogram[static_cast<std::size_t>(correct_drafts)];
    spec_log_accept_tokens_ += correct_drafts + 1;
    spec_log_correct_drafts_ += correct_drafts;
    ++spec_log_forward_ct_;
    metrics.model_input_tokens +=
        static_cast<std::int64_t>(output.token_ids.size());
    metrics.timed_decode_tokens += output.token_ids.size();
    if (batch_size >= 2)
      metrics.decode_tokens_batch_ge_2 += output.token_ids.size();
    if (!runtime.first_token)
      runtime.first_token = Clock::now();
    runtime.token_history.insert(runtime.token_history.end(),
                                 output.token_ids.begin(),
                                 output.token_ids.end());
    // The runner truncated the accepted chain at its first stop token; a
    // stop string can end it earlier (finished_len).
    const auto decision = grammar.error ? std::optional<FinishDecision>{}
                                        : finish_decision(runtime, output.token_ids.size());
    const std::optional<FinishReason> finish = grammar.error
        ? std::optional<FinishReason>{grammar_accept_finish(*grammar.error)} : stop_finish(decision);
    if (output.stopped && !finish)
      throw std::logic_error("speculative stop disagrees with update_finish_state");
    std::size_t kept = output.token_ids.size();
    if (decision) {
      kept = static_cast<std::size_t>(decision->finished_len) -
             runtime.req->output_ids.size();
      runtime.token_history.resize(runtime.token_history.size() -
                                   (output.token_ids.size() - kept));
    }
    if (runtime.sampling.return_logprobs && output.logprobs.defined()) {
      for (std::size_t index = 0; index < kept; ++index) {
        scheduler_ipc::BatchTokenIDOutput::TokenLogprob entry;
        entry.token_id = output.token_ids[index];
        entry.logprob = output.logprobs[index].item<float>();
        for (std::uint32_t k = 0; k < runtime.sampling.top_logprobs; ++k) {
          entry.top_token_ids.push_back(static_cast<std::uint32_t>(output.top_indices[index][k].item<std::int64_t>()));
          entry.top_logprobs.push_back(output.top_values[index][k].item<float>());
        }
        runtime.logprobs.push_back(std::move(entry));
      }
    }
    ++runtime.spec_rounds;
    runtime.spec_end_before_last = runtime.spec_end_last;
    runtime.spec_end_last = req->output_ids.size() + kept;
    std::vector<SchedulerTokenId> emitted(
        output.token_ids.begin(),
        output.token_ids.begin() + static_cast<std::ptrdiff_t>(kept));
    return {req->rid, std::nullopt, finish,
            static_cast<std::uint64_t>(emitted.size()), std::move(emitted)};
  }

  // Collects `launched` and returns the decode results of the rows of
  // `batch` (a subset of the step's rows).
  std::vector<DecodeResult> collect_for(const PendingSpeculative &launched,
                                        const ScheduleBatch &batch,
                                        EpochMetrics &metrics) {
    std::vector<SpeculativeModelOutput> outputs =
        worker_->collect_speculative_step(launched.step,
                                         collect_requests(launched.step_reqs));
    complete_verify_rows(launched.step_reqs, launched.cache_plan, outputs, &launched.grammar_tokens);
    std::vector<DecodeResult> results;
    results.reserve(batch.reqs.size());
    const auto accept_before = spec_log_accept_tokens_;
    for (const ReqPtr &req : batch.reqs) {
      const auto row = std::find_if(
          launched.step_reqs.begin(), launched.step_reqs.end(),
          [&](const ReqPtr &step_req) { return step_req->rid == req->rid; });
      if (row == launched.step_reqs.end())
        throw std::logic_error("decode row was not in the launched step");
      results.push_back(speculative_result(
          req,
          outputs[static_cast<std::size_t>(row - launched.step_reqs.begin())],
          batch.reqs.size(), metrics,
          launched.grammar_tokens.contains(req->rid) ? &launched.grammar_tokens.at(req->rid) : nullptr));
    }
    finish_step(launched.step_stats, batch.reqs.size(), spec_log_accept_tokens_ - accept_before);
    return results;
  }

  // Collects the pending step and completes the scheduler batch it owes.
  void complete_pending(EpochResult &result) {
    PendingSpeculative pending = std::move(*pending_speculative_);
    pending_speculative_.reset();
    if (pending.batch.reqs.empty()) {
      // All rows finished in the preceding epoch. Their terminal output was
      // sent then; only drain the discarded overlap step before releasing
      // its resources or admitting another request.
      (void)worker_->collect_speculative_step(
          pending.step, collect_requests(pending.step_reqs));
      apply_deferred();
      if (tp_rank_ == 0 && std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr)
        trace_terminal_overlap("drained", "speculative", last_epoch_);
      return;
    }
    const std::vector<DecodeResult> results =
        collect_for(pending, pending.batch, result.metrics);
    SchedulerOutputBatch completed =
        scheduler_->complete_decode(pending.batch, results);
    apply_forward_releases(completed.releases, pending.batch.reqs);
    append_output(result.scheduler_output, std::move(completed));
    apply_deferred();
  }

  // The decode memory check runs before another overlap launch. The cache owns
  // KV prepared for the pending step; Req's committed/allocated accounting has
  // not consumed that result yet and would undercount it.
  [[nodiscard]] bool check_overlap_decode_capacity(const ScheduleBatch &batch) const {
    std::int64_t required = 0;
    for (const auto &req : batch.reqs) {
      const auto &cache = runtimes_.at(req->rid).cache;
      required += decode_kv_tokens_required(
          cache.kv_committed_len, static_cast<std::int64_t>(cache.kv.size()),
          info_.kv_page_size, scheduler_->config().decode_reserve_tokens);
    }
    // A pending terminal result can release the missing pages. On failure
    // collect it before planning/retracting, instead of attempting allocation.
    return cache_->check_decode_capacity(required);
  }

  // Overlap: launch the next step on the device state of the pending one, then
  // process the pending one. Taken when the next batch is a decode of the same
  // rows: every row still speculates and no prefill can run. A storage
  // admission pass may already have found no candidate; otherwise infer this
  // from the queue and the lagged admission batch. Result processing must not
  // reopen that saved admission decision. A prefill/decode interval also defers
  // admission, including continuation of a chunked prefill.
  [[nodiscard]] bool can_overlap_pending(const ScheduleBatch &batch,
                                         bool prefill_checked) const {
    if (!pending_speculative_)
      return false;
    const bool prefill_deferred = scheduler_->prefill_deferred();
    if (scheduler_->chunked_req() && !prefill_deferred)
      return false;
    if (!prefill_checked && !scheduler_->waiting_queue().empty() && !prefill_deferred &&
        !prefill_admission_blocked(pending_speculative_->admission_batch,
                                   scheduler_->config()))
      return false;
    if (batch.reqs.empty() ||
        static_cast<std::int64_t>(batch.reqs.size()) >
            worker_->max_speculative_step_batch())
      return false;
    return std::all_of(batch.reqs.begin(), batch.reqs.end(),
                       [this](const ReqPtr &req) {
                         return speculative_eligible(req);
                       }) && check_overlap_decode_capacity(batch);
  }

  // Whether the speculative round in flight may emit the last output of
  // every row of `batch`: a verify emits at most its width (the verify
  // tokens of a chain, the depth of a tree). A round launched before that
  // result is collected would then run whole for finished requests, ahead of
  // the next arrival. Collecting first costs the overlap of these last rounds
  // only. Penalizers and grammars read the host-visible tokens, which an
  // overlapped launch sees one round late, so those rows keep the overlap and
  // its outputs. Attention-DP shards agree on overlap through their own
  // exchange and keep it.
  [[nodiscard]] bool may_all_finish_inflight(const ScheduleBatch &batch) const {
    if (dp_attn_ || spec_dp_ || batch.reqs.empty()) return false;
    const auto &spec = info_.speculative;
    const std::int64_t width = spec.eagle_topk > 1
                                   ? std::min(spec.num_draft_tokens, spec.num_steps + 1)
                                   : spec.num_draft_tokens;
    return width > 1 && std::all_of(batch.reqs.begin(), batch.reqs.end(),
                                    [&](const ReqPtr &req) {
                                      const Runtime &runtime = runtimes_.at(req->rid);
                                      return runtime.penalty_row < 0 && !runtime.constraint &&
                                             req->remaining_new_tokens() <= width;
                                    });
  }

  [[nodiscard]] bool
  execute_overlapped(const scheduler_ipc::SchedulerStep &step,
                     const PlanReady &plan_ready,
                     EpochResult &result, const ScheduleBatch &next_batch) {
    const std::vector<ReqPtr> &rows = next_batch.reqs;
    HybridVerifyPlan cache_plan = prepare_verify(rows);
    const auto step_stats = start_step(next_batch);
    std::optional<SpeculativeStep> launched = launch_speculative(next_batch, cache_plan);
    if (!launched)
      return false;
    PendingSpeculative previous = std::move(*pending_speculative_);
    pending_speculative_ = PendingSpeculative{std::move(*launched), rows, {},
                                              std::move(cache_plan),
                                              scheduler_->running_batch(), step_stats};
    const auto model_begin = Clock::now();
    const std::vector<DecodeResult> results =
        collect_for(previous, previous.batch, result.metrics);
    SchedulerOutputBatch completed =
        scheduler_->complete_decode(previous.batch, results);
    apply_releases(completed.releases);
    append_output(result.scheduler_output, std::move(completed));
    // The step after it is already launched: process this result now.
    process_pending_results();

    // The scheduler's next batch: a decode of the rows that did not finish.
    // Admission waits for the next epoch: batch N + 1 is planned before batch N
    // is processed.
    NextBatchPlan plan = scheduler_->get_next_batch_to_run(
        observe_resources(), PlanScope::kDecodeOnly);
    append_output(result.scheduler_output, std::move(plan.output));
    result.scheduler_output.releases.insert(
        result.scheduler_output.releases.end(), plan.releases.begin(),
        plan.releases.end());
    apply_releases(plan.releases);
    const ScheduleBatch planned =
        plan.batch_to_run ? *plan.batch_to_run : ScheduleBatch{};
    std::vector<ReqPtr> live;
    for (const ReqPtr &req : rows) {
      if (!req->finished())
        live.push_back(req);
    }
    const bool same_rows =
        plan.batch_to_run &&
        planned.forward_mode == ForwardMode::DECODE &&
        planned.reqs.size() == live.size() &&
        std::equal(planned.reqs.begin(), planned.reqs.end(), live.begin(),
                   [](const ReqPtr &lhs, const ReqPtr &rhs) {
                     return lhs->rid == rhs->rid;
                   });
    result.mode = planned.forward_mode;
    result.metrics.mode = planned.forward_mode;
    result.metrics.request_count = planned.reqs.size();
    if (consensus_digests())
      result.plan_digest =
          plan.batch_to_run
              ? batch_plan_digest(step.epoch, planned, views_for(planned),
                                  current_graph_state())
              : batch_plan_digest(step.epoch, std::nullopt, {},
                                  current_graph_state());
    invoke_plan_ready(plan_ready, step.epoch, result.plan_digest,
                                 [this, &planned]() {
                                   abort_consensus_batch(planned);
                                 });
    if (!plan.batch_to_run) {
      // Return batch N's terminal result without waiting for the already
      // launched batch N+1. Keep its rows alive through the existing
      // deferred-release mechanism and drain it on the next epoch.
      pending_speculative_->batch = ScheduleBatch{};
      if (tp_rank_ == 0 && std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr)
        trace_terminal_overlap("deferred", "speculative", last_epoch_);
    } else if (same_rows) {
      pending_speculative_->batch = planned;
    } else {
      // Retraction or aborts changed the batch: process the step just
      // launched now, for the rows the scheduler still runs.
      PendingSpeculative current = std::move(*pending_speculative_);
      pending_speculative_.reset();
      if (planned.forward_mode != ForwardMode::DECODE)
        throw std::logic_error("decode-only planning returned a non-decode batch");
      const std::vector<DecodeResult> current_results =
          collect_for(current, planned, result.metrics);
      append_output(result.scheduler_output,
                    scheduler_->complete_decode(planned, current_results));
    }
    result.metrics.model_seconds =
        std::chrono::duration<double>(Clock::now() - model_begin).count();
    apply_deferred();
    return true;
  }

  // Ordinary decode rows the overlapped step serves: every row outside a
  // speculative session.
  [[nodiscard]] bool overlap_eligible(const ReqPtr &req) const {
    const Runtime &runtime = runtimes_.at(req->rid);
    return !runtime.speculative_ready && req->remaining_new_tokens() > 0 &&
           !req->output_ids.empty();
  }

  // Records a request's new output token: its history, and for the
  // penalizers which epoch launched the batch that produced it.
  void note_token(Runtime &runtime, std::uint32_t token, std::uint64_t epoch) {
    if (!runtime.first_token)
      runtime.first_token = Clock::now();
    runtime.outputs_before_last_token = runtime.req->output_ids.size();
    runtime.last_token_epoch = epoch;
    runtime.token_history.push_back(token);
  }

  // The SamplingBatchInfo of an overlapped decode step's rows, whose last
  // input tokens sit at `positions`.
  SamplingBatchInfo decode_sampling_info(const std::vector<ReqPtr> &rows,
                                         std::span<const std::int64_t> positions) {
    std::vector<SamplingRow> sampling_rows;
    sampling_rows.reserve(rows.size());
    for (std::size_t row = 0; row < rows.size(); ++row) {
      Runtime &runtime = runtimes_.at(rows[row]->rid);
      // A rider's token is dropped: no grammar mask.
      SamplingRow sampling_row{&runtime.sampling, runtime.penalty_row,
                               rows[row]->finished() || is_rider(rows[row]->rid)
                                   ? nullptr : runtime.constraint.get()};
      sampling_row.position = positions[row];
      sampling_row.sampling_seed = rows[row]->sampling_seed;
      sampling_rows.push_back(sampling_row);
    }
    return SamplingBatchInfo(sampling_rows, info_.vocab_size, device_, penalizers_.get(),
                             deterministic_inference_);
  }

  // The scheduler result of one decode row of an overlapped step.
  DecodeResult overlapped_decode_result(const ReqPtr &req, const SampledToken &sampled,
                                        std::uint64_t launch_epoch) {
    Runtime &runtime = runtimes_.at(req->rid);
    if (sampled.logprob)
      runtime.logprobs.push_back(token_logprob(sampled));
    note_token(runtime, sampled.token_id, launch_epoch);
    return {req->rid, sampled.token_id,
            sampled.grammar_error
                ? std::optional<FinishReason>{grammar_accept_finish(*sampled.grammar_error)}
                : stop_reason(runtime), /*rng_advance=*/0};
  }

  // Collects `launched` and returns the decode results of the rows of
  // `batch` (a subset of the step's rows; a row that finished since the
  // launch rode in the step and its token is dropped).
  std::vector<DecodeResult> collect_decode_for(PendingDecode &launched,
                                               const ScheduleBatch &batch,
                                               EpochMetrics &metrics) {
    const std::vector<SampledToken> tokens = worker_->collect_decode_step(launched.step);
    complete_decode_rows(launched.step_reqs, launched.cache_plan, batch);
    if (std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr) {
      write_trace("overlapped_decode batch=" + std::to_string(launched.step_reqs.size()) +
                  " collected=" + std::to_string(batch.reqs.size()) + "\n");
    }
    std::vector<DecodeResult> results;
    results.reserve(batch.reqs.size());
    for (const ReqPtr &req : batch.reqs) {
      const auto row = std::find_if(
          launched.step_reqs.begin(), launched.step_reqs.end(),
          [&](const ReqPtr &step_req) { return step_req->rid == req->rid; });
      if (row == launched.step_reqs.end())
        throw std::logic_error("decode row was not in the launched step");
      results.push_back(overlapped_decode_result(
          req, tokens[static_cast<std::size_t>(row - launched.step_reqs.begin())],
          launched.launch_epoch));
    }
    metrics.model_input_tokens += static_cast<std::int64_t>(batch.reqs.size());
    metrics.timed_decode_tokens += batch.reqs.size();
    if (batch.reqs.size() >= 2)
      metrics.decode_tokens_batch_ge_2 += batch.reqs.size();
    finish_step(launched.step_stats, batch.reqs.size(), batch.reqs.size());
    return results;
  }

  void complete_pending_decode(EpochResult &result) {
    PendingDecode pending = std::move(*pending_decode_);
    pending_decode_.reset();
    // Rows retracted by the following admission are dropped here. Their queued
    // device result still needs draining.
    pending.batch.reqs.erase(
        std::remove_if(pending.batch.reqs.begin(), pending.batch.reqs.end(),
                       [](const ReqPtr &req) { return req->kv.is_released(); }),
        pending.batch.reqs.end());
    if (pending.batch.reqs.empty()) {
      (void)worker_->collect_decode_step(pending.step);
      if (pending.batch.forward_mode == ForwardMode::DECODE)
        (void)scheduler_->complete_decode(pending.batch, {});
      apply_deferred();
      if (tp_rank_ == 0 && std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr)
        trace_terminal_overlap("drained", "decode", last_epoch_);
      return;
    }
    const std::vector<DecodeResult> results =
        collect_decode_for(pending, pending.batch, result.metrics);
    SchedulerOutputBatch completed =
        scheduler_->complete_decode(pending.batch, results);
    apply_forward_releases(completed.releases, pending.batch.reqs);
    append_output(result.scheduler_output, std::move(completed));
    apply_deferred();
  }

  enum class OverlapLaunch { kNone, kLaunched, kExit };

  // Starts overlap scheduling for an ordinary decode batch of greedy rows
  // that a decode graph bucket holds: launches its step and keeps it
  // pending. kNone (nothing launched) runs the batch synchronously. Under DP
  // attention the step is admitted locally, then synchronized and always
  // launched; graph or eager follows the global vote. kExit: a peer is shutting
  // down, nothing launched.
  [[nodiscard]] OverlapLaunch launch_overlapped_decode(const ScheduleBatch &main,
                                                       const ScheduleBatch &original,
                                                       const DecodeGraphPlan &graph_plan,
                                                       const HybridDecodePlan &cache_plan,
                                                       const StepCounterBatch &step_stats,
                                                       EpochMetrics &metrics,
                                                       const DecodeInput *input = nullptr) {
    if (schedule_.disable_overlap_schedule || main.forward_mode != ForwardMode::DECODE || main.reqs.empty() ||
        main.reqs.size() != original.reqs.size() ||
        (dp_attn_ ? !dp_overlap_decode_
                  : graph_plan.execution_kind == DecodeGraphExecutionKind::Eager) ||
        static_cast<std::int64_t>(main.reqs.size()) > worker_->max_decode_step_batch() ||
        !std::all_of(main.reqs.begin(), main.reqs.end(),
                     [this, input](const ReqPtr &req) {
                       return input ? !runtimes_.at(req->rid).speculative_ready &&
                                          req->remaining_new_tokens() > 0
                                    : overlap_eligible(req);
                     }))
      return OverlapLaunch::kNone;
    std::vector<std::int64_t> positions;
    std::vector<std::int64_t> seeds;
    positions.reserve(main.reqs.size());
    seeds.reserve(main.reqs.size());
    for (const ReqPtr &req : main.reqs) {
      positions.push_back(req->kv.kv_committed_len);
      seeds.push_back(input ? -1 : static_cast<std::int64_t>(req->output_ids.back()));
    }
    std::optional<ScheduleBatch> synced;
    if (dp_attn_) {
      synced = dp_relay_sync_batch(main.reqs, positions);
      if (dp_attn_->prepare_mlp_sync_batch(synced).any_shutting_down)
        return OverlapLaunch::kExit;
    }
    // The decode penalizer feed, then the step sampled on the device. A
    // device-input step launches before its predecessor's result is processed;
    // only grammars delay sampling until that result has advanced their
    // matcher.
    cumulate_penalty_output_tokens(main.reqs);
    const SamplingBatchInfo sampling = decode_sampling_info(main.reqs, positions);
    const bool delay_sample = input && std::any_of(
        sampling.grammars.begin(), sampling.grammars.end(),
        [](const TokenConstraint *grammar) { return grammar != nullptr; });
    std::optional<DecodeStep> launched;
    worker_->set_hicache_consumer(main.hicache_consumer_index);
    if (synced) {
      launched = worker_->launch_dp_decode_step(
          *synced, state_slots_of(main.reqs), positions, seeds, decode_track_slots(cache_plan),
          delay_sample ? nullptr : &sampling, input);
    } else if (input) {
      launched = worker_->launch_decode_step_from_device(
          state_slots_of(main.reqs), positions, *input, decode_track_slots(cache_plan),
          delay_sample ? nullptr : &sampling);
    } else {
      launched = worker_->launch_decode_step(state_slots_of(main.reqs), positions, seeds,
                                            decode_track_slots(cache_plan), &sampling);
    }
    if (!launched)
      return OverlapLaunch::kNone;
    note_overlapped_decode_graph(*launched, synced ? &*synced : nullptr, main.reqs.size(),
                                 metrics);
    pending_decode_ = PendingDecode{std::move(*launched), main.reqs, original, cache_plan,
                                    last_epoch_, scheduler_->running_batch(), step_stats,
                                    delay_sample};
    return OverlapLaunch::kLaunched;
  }

  // As can_overlap_pending, for an ordinary decode step.
  [[nodiscard]] bool can_overlap_decode(const ScheduleBatch &batch) const {
    if (!pending_decode_)
      return false;
    const bool prefill_deferred = scheduler_->prefill_deferred();
    if (scheduler_->chunked_req() && !prefill_deferred)
      return false;
    if (!scheduler_->waiting_queue().empty() && !prefill_deferred &&
        !prefill_admission_blocked(pending_decode_->admission_batch,
                                   scheduler_->config()))
      return false;
    if (batch.reqs.empty() ||
        static_cast<std::int64_t>(batch.reqs.size()) >
            worker_->max_decode_step_batch())
      return false;
    return std::all_of(batch.reqs.begin(), batch.reqs.end(),
                       [this](const ReqPtr &req) {
                         return overlap_eligible(req);
                       }) && check_overlap_decode_capacity(batch);
  }

  // Launches the next decode step of the pending rows from the device state the
  // pending step leaves, then processes the pending step, as execute_overlapped
  // does for speculative steps.
  [[nodiscard]] bool
  execute_overlapped_decode(const scheduler_ipc::SchedulerStep &step,
                            const PlanReady &plan_ready,
                            EpochResult &result, const ScheduleBatch &next_batch) {
    const std::vector<ReqPtr> &rows = next_batch.reqs;
    std::vector<std::int64_t> positions;
    positions.reserve(rows.size());
    for (const ReqPtr &req : rows)
      positions.push_back(req->kv.kv_committed_len + 1);
    const std::vector<std::int64_t> seeds(rows.size(), -1);
    // DP attention: this launch's MLP sync; the step is then committed whatever
    // the global vote.
    std::optional<ScheduleBatch> synced;
    if (dp_attn_) {
      synced = dp_relay_sync_batch(rows, positions);
      if (dp_attn_->prepare_mlp_sync_batch(synced).any_shutting_down) {
        result.should_exit = true;
        return true;
      }
    }
    HybridDecodePlan cache_plan = prepare_decode(rows);
    // prepare_for_decode snapshots the penalties before the pending result is
    // processed. Sample after the forward; only grammars need the previous
    // result to advance their host matcher before sampling.
    cumulate_penalty_output_tokens(rows);
    const SamplingBatchInfo sampling = decode_sampling_info(rows, positions);
    const bool delay_sample = std::any_of(
        sampling.grammars.begin(), sampling.grammars.end(),
        [](const TokenConstraint *grammar) { return grammar != nullptr; });
    const auto step_stats = start_step(next_batch);
    worker_->set_hicache_consumer(next_batch.hicache_consumer_index);
    std::optional<DecodeStep> launched =
        synced ? std::optional<DecodeStep>(worker_->launch_dp_decode_step(
                     *synced, state_slots_of(rows), positions, seeds,
                     decode_track_slots(cache_plan), delay_sample ? nullptr : &sampling, nullptr))
               : worker_->launch_decode_step(state_slots_of(rows), positions, seeds,
                                             decode_track_slots(cache_plan),
                                             delay_sample ? nullptr : &sampling);
    if (!launched)
      throw std::logic_error("decode step could not use its placed KV");
    note_overlapped_decode_graph(*launched, synced ? &*synced : nullptr, rows.size(),
                                 result.metrics);
    PendingDecode previous = std::move(*pending_decode_);
    pending_decode_ = PendingDecode{std::move(*launched), rows, {}, std::move(cache_plan),
                                    last_epoch_, scheduler_->running_batch(), step_stats};
    const auto model_begin = Clock::now();
    const std::vector<DecodeResult> results =
        collect_decode_for(previous, previous.batch, result.metrics);
    SchedulerOutputBatch completed =
        scheduler_->complete_decode(previous.batch, results);
    apply_releases(completed.releases);
    append_output(result.scheduler_output, std::move(completed));
    // The step after it is already launched: process this result now.
    process_pending_results();

    NextBatchPlan plan = scheduler_->get_next_batch_to_run(
        observe_resources(), scheduler_->config().decode_reserve_tokens == 1
                                 ? PlanScope::kLaunchedDecode
                                 : PlanScope::kDecodeOnly);
    append_output(result.scheduler_output, std::move(plan.output));
    result.scheduler_output.releases.insert(
        result.scheduler_output.releases.end(), plan.releases.begin(),
        plan.releases.end());
    apply_releases(plan.releases);
    const ScheduleBatch planned =
        plan.batch_to_run ? *plan.batch_to_run : ScheduleBatch{};
    std::vector<ReqPtr> live;
    for (const ReqPtr &req : rows) {
      if (!req->finished())
        live.push_back(req);
    }
    const bool same_rows =
        plan.batch_to_run &&
        planned.forward_mode == ForwardMode::DECODE &&
        planned.reqs.size() == live.size() &&
        std::equal(planned.reqs.begin(), planned.reqs.end(), live.begin(),
                   [](const ReqPtr &lhs, const ReqPtr &rhs) {
                     return lhs->rid == rhs->rid;
                   });
    result.mode = planned.forward_mode;
    result.metrics.mode = planned.forward_mode;
    result.metrics.request_count = planned.reqs.size();
    if (consensus_digests())
      result.plan_digest =
          plan.batch_to_run
              ? batch_plan_digest(step.epoch, planned, views_for(planned),
                                  current_graph_state())
              : batch_plan_digest(step.epoch, std::nullopt, {},
                                  current_graph_state());
    invoke_plan_ready(plan_ready, step.epoch, result.plan_digest,
                                 [this, &planned]() {
                                   abort_consensus_batch(planned);
                                 });
    if (delay_sample)
      worker_->sample_decode_step(pending_decode_->step, sampling);
    if (!plan.batch_to_run) {
      // Do not put the discarded extra decode on the terminal token's
      // latency path. Deferred releases retain its rows until next epoch.
      pending_decode_->batch = ScheduleBatch{};
      if (tp_rank_ == 0 && std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr)
        trace_terminal_overlap("deferred", "decode", last_epoch_);
    } else if (same_rows) {
      pending_decode_->batch = planned;
    } else {
      // Retraction or aborts changed the batch: process the step just
      // launched now, for the rows the scheduler still runs.
      PendingDecode current = std::move(*pending_decode_);
      pending_decode_.reset();
      if (planned.forward_mode != ForwardMode::DECODE)
        throw std::logic_error("decode-only planning returned a non-decode batch");
      const std::vector<DecodeResult> current_results =
          collect_decode_for(current, planned, result.metrics);
      append_output(result.scheduler_output,
                    scheduler_->complete_decode(planned, current_results));
    }
    result.metrics.model_seconds =
        std::chrono::duration<double>(Clock::now() - model_begin).count();
    apply_deferred();
    return true;
  }

  // An epoch reports one event per request: when it both completes a pending
  // overlapped step and runs another batch for the same request, the tokens
  // of the later event follow the earlier one's.
  static void append_output(SchedulerOutputBatch &target,
                            SchedulerOutputBatch source) {
    for (TokenOutputEvent &event : source.events) {
      const auto existing =
          std::find_if(target.events.begin(), target.events.end(),
                       [&](const TokenOutputEvent &item) { return item.rid == event.rid; });
      if (existing == target.events.end()) {
        target.events.push_back(std::move(event));
        continue;
      }
      existing->token_ids.insert(existing->token_ids.end(), event.token_ids.begin(),
                                 event.token_ids.end());
      if (event.finished_reason)
        existing->finished_reason = std::move(event.finished_reason);
    }
    target.releases.insert(target.releases.end(),
                           std::make_move_iterator(source.releases.begin()),
                           std::make_move_iterator(source.releases.end()));
  }

  EpochResult abort(const scheduler_ipc::AbortReq &request) {
    scheduler_ipc::validate(request);
    // Aborting a running request: it rides its next step and finishes with that
    // step's result.
    grammar_manager_.abort_requests(request.request_id, request.abort_all);
    NextBatchPlan plan = scheduler_->abort_request(
        request.request_id, request.abort_all, true, request.abort_message);
    EpochResult result;
    result.epoch = last_epoch_;
    result.metrics.resources_before = observe_resources();
    if (consensus_digests())
      result.plan_digest = batch_plan_digest(last_epoch_, std::nullopt, {},
                                                  current_graph_state());
    result.scheduler_output = std::move(plan.output);
    const auto states = result_states(result.scheduler_output);
    result.result_digest =
        batch_result_digest(result.epoch, result.scheduler_output, states);
    result.scheduler_output.releases.insert(
        result.scheduler_output.releases.end(), plan.releases.begin(),
        plan.releases.end());
    apply_releases(result.scheduler_output.releases);
    result.metrics.epoch = result.epoch;
    observe_after_epoch(result.metrics);
    result.token_output = make_wire_output(result.scheduler_output,
                                           result.epoch, result.plan_digest);
    erase_terminal(result.scheduler_output);
    return result;
  }

  SchedulerOutputBatch fail_batch(const ScheduleBatch &batch,
                                  const std::string &message) {
    SchedulerOutputBatch output;
    const FinishReason::Kind kind = is_resource_failure(message)
                                        ? FinishReason::Kind::kResourceExhausted
                                        : FinishReason::Kind::kError;
    for (const ReqPtr &req : batch.reqs) {
      if (!req || req->finished())
        continue;
      Runtime &runtime = runtimes_.at(req->rid);
      release_runtime(runtime);
      (void)scheduler_->abort_request(req->rid, false, false);
      req->finished_reason = FinishReason{kind, message};
      (void)RequestRetirer::release(req);
      output.events.push_back({req->rid, {}, req->finished_reason});
    }
    return output;
  }

  void abort_consensus_batch(const ScheduleBatch &batch) noexcept {
    for (const ReqPtr &req : batch.reqs) {
      if (!req)
        continue;
      const auto runtime = runtimes_.find(req->rid);
      if (runtime != runtimes_.end())
        release_runtime(runtime->second);
      try {
        (void)scheduler_->abort_request(req->rid, false, false);
      } catch (...) {
        // invoke_plan_ready preserves and rethrows the transport
        // exception. The supervisor will terminate the full TP group.
      }
      (void)RequestRetirer::release(req);
      runtimes_.erase(req->rid);
    }
  }

  // Result processing of a launched batch (see BatchCompletion). Sampling runs
  // immediately after the forward; only host result collection belongs to the
  // next epoch's result processing.
  void launch_batch_sample(BatchCompletion &c) {
    if (c.sample_launched)
      return;
    const ScheduleBatch &main = c.main;
    const bool speculative_batch = c.speculative_batch;
    auto &logits_by_request = c.logits_by_request;
    auto &direct_batch_logits = c.direct_batch_logits;
    auto &direct_batch_rids = c.direct_batch_rids;
    auto &speculative_decodes = c.speculative_decodes;
    auto &draft_extends = c.draft_extends;
    auto &stepped_tokens = c.stepped_tokens;
    // Sampling over every row with logits (the whole batch is sampled): a
    // middle chunk's or a prefill-only request's token is dropped. A batch of
    // prefill-only requests is not sampled (is_prefill_only).
    auto &sample_reqs = c.sample_reqs;
    std::vector<bool> keeps_token;
    std::vector<ReqPtr> sampled_decode_reqs;
    bool prefill_only_batch = true;
    // A rider is sampled with the batch and its token dropped.
    for (std::size_t row = 0; row < main.reqs.size(); ++row) {
      const ReqPtr &req = main.reqs[row];
      const bool prefill = row < main.num_prefill_reqs;
      if (!prefill && (speculative_decodes.contains(req->rid) ||
                       stepped_tokens.contains(req->rid) ||
                       (speculative_batch && rounds_)))
        continue;
      if (!logits_by_request.contains(req->rid))
        throw std::logic_error("sample-producing row has no model logits");
      const bool middle = prefill && req->extend_range &&
                          req->extend_range->end < req->sequence_length();
      const bool prefill_only = prefill && req->remaining_new_tokens() == 0;
      prefill_only_batch &= prefill_only;
      sample_reqs.push_back(req);
      keeps_token.push_back(!middle && !prefill_only && !is_rider(req->rid));
      if (!prefill)
        sampled_decode_reqs.push_back(req);
    }
    auto run_draft_extends = [&] {
      std::vector<SpeculativePrefillRequest> requests;
      // Preserve scheduler order, including interleaved middle/final chunks.
      for (const auto &req : main.reqs) {
        const auto it = draft_extends.find(req->rid);
        if (it == draft_extends.end() || !it->second.tail_token.defined())
          continue;
        const auto &extend = it->second;
        requests.push_back({runtimes_.at(req->rid).model_state_slot,
            extend.start, extend.token_ids, extend.positions,
            extend.hidden_states, extend.tail_token, extend.seed, extend.input_embeds,
            extend.mrope_positions});
      }
      if (dp_draft_prefill_sync_ && main.num_prefill_reqs) run_dp_draft_prefill(requests);
      else if (!requests.empty()) worker_->extend_speculative_batch(requests);
    };
    if (!sample_reqs.empty() && !prefill_only_batch) {
      cumulate_penalty_output_tokens(sampled_decode_reqs);
      // LogitsProcessor hands the sampler float32 next-token logits.
      bool whole_batch = direct_batch_logits &&
                         direct_batch_rids.size() == sample_reqs.size();
      for (std::size_t row = 0; whole_batch && row < sample_reqs.size(); ++row)
        whole_batch = direct_batch_rids[row] == sample_reqs[row]->rid;
      at::Tensor logits;
      if (whole_batch) {
        logits = direct_batch_logits->to(at::kFloat).contiguous();
      } else {
        std::vector<at::Tensor> rows;
        rows.reserve(sample_reqs.size());
        for (const ReqPtr &req : sample_reqs)
          rows.push_back(logits_by_request.at(req->rid));
        logits = at::stack(rows).to(at::kFloat).contiguous();
      }
      c.sample = launch_sample(sample_reqs, logits, keeps_token);
      // The EAGLE worker feeds the sampled device token to draft extend
      // before the scheduler collects its host output. Waiting here
      // would drain target prefill before any draft work can be queued.
      for (std::size_t row = 0; row < sample_reqs.size(); ++row) {
        if (!keeps_token[row])
          continue;
        const auto extend = draft_extends.find(sample_reqs[row]->rid);
        if (extend == draft_extends.end())
          continue;
        extend->second.tail_token = c.sample->token_ids.narrow(0, row, 1);
        extend->second.seed = true;
      }
      run_draft_extends();
    } else {
      run_draft_extends();
    }
    c.sample_launched = true;
  }

  void complete_batch(BatchCompletion &c, EpochResult &result) {
    const auto accept_before = spec_log_accept_tokens_;
    const ScheduleBatch &original = c.original;
    const std::size_t prefill_rows = c.prefill_rows;
    const std::vector<ReqPtr> &decode_reqs = c.decode_reqs;
    const std::vector<ReqPtr> &step_decode_reqs = c.step_decode_reqs;
    const bool speculative_batch = c.speculative_batch;
    HybridDecodePlan &decode_plan = c.decode_plan;
    auto &speculative_decodes = c.speculative_decodes;
    auto &draft_extends = c.draft_extends;
    auto &round_results = c.round_results;
    std::vector<PrefillResult> prefill_results;
    std::vector<DecodeResult> decode_results;
    launch_batch_sample(c);
    std::unordered_map<std::string, SampledToken> sampled = std::move(c.stepped_tokens);
    if (c.sample) {
      std::vector<SampledToken> tokens = worker_->collect_sample(*c.sample);
      for (std::size_t row = 0; row < c.sample_reqs.size(); ++row)
        sampled.emplace(c.sample_reqs[row]->rid, std::move(tokens[row]));
    }
    for (std::size_t row = 0; row < original.reqs.size(); ++row) {
      const ReqPtr &req = original.reqs[row];
      const bool prefill = row < original.num_prefill_reqs;
      // The preceding prefill can retire a row after this decode launched.
      // Drain its sample above, but do not append the discarded rider token
      // to history/logprobs or run its finish logic a second time.
      if (!prefill && req->finished()) continue;
      if (prefill && original.prefix_lens.at(row) + original.extend_lens.at(row) <
                         req->sequence_length()) {
        continue;
      }
      Runtime &runtime = runtimes_.at(req->rid);
      if (prefill && original.prefill_merged && !runtime.admitted)
        continue;
      if (const auto round = round_results.find(req->rid);
          !prefill && round != round_results.end()) {
        decode_results.push_back(std::move(round->second));
        continue;
      }
      const auto speculative_decode = speculative_decodes.find(req->rid);
      if (!prefill && speculative_decode != speculative_decodes.end()) {
        decode_results.push_back(speculative_result(
            req, speculative_decode->second, original.reqs.size(),
            result.metrics));
        continue;
      }
      if (prefill && req->remaining_new_tokens() == 0) {
        prefill_results.push_back({req->rid, std::nullopt, std::nullopt,
                                   /*rng_advance=*/0});
        continue;
      }
      const SampledToken &token_sample = sampled.at(req->rid);
      const std::uint32_t token = token_sample.token_id;
      if (token_sample.logprob)
        runtime.logprobs.push_back(token_logprob(token_sample));
      note_token(runtime, token, c.launch_epoch);
      const std::optional<FinishReason> finish = token_sample.grammar_error
          ? std::optional<FinishReason>{grammar_accept_finish(*token_sample.grammar_error)}
          : stop_reason(runtime);
      if (prefill) {
        const auto extend = draft_extends.find(req->rid);
        if (extend != draft_extends.end()) {
          const bool seed = !finish;
          // The device seed is already queued. Host finish processing
          // decides whether it will be used; terminal rows release it
          // through the ordinary request lifecycle without a decode.
          runtime.speculative_ready = seed;
          if (std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr) {
            write_trace("speculative_prefill rid=" + runtime.req->rid +
                        " ready=" + (seed ? "1" : "0") + "\n");
          }
        }
      }
      if (prefill) {
        prefill_results.push_back(
            {req->rid, token, finish, /*rng_advance=*/0});
      } else {
        decode_results.push_back(
            {req->rid, token, finish, /*rng_advance=*/0});
      }
    }

    // EAGLE: the draft prefill runs right after the target prefill, over each
    // prefill row's tokens shifted left by one with its tail token last (the
    // sampled token when the prompt is complete, else the next prompt token).
    if (rounds_ && prefill_rows != 0) {
      std::vector<std::int64_t> ids;
      for (std::size_t row = 0; row < prefill_rows; ++row) {
        const auto &history = runtimes_.at(original.reqs[row]->rid).token_history;
        const std::int64_t begin = original.prefix_lens[row];
        const std::int64_t count = original.extend_lens[row];
        for (std::int64_t index = 1; index < count; ++index)
          ids.push_back(history[static_cast<std::size_t>(begin + index)]);
        const std::int64_t tail = begin + count;
        ids.push_back(tail < static_cast<std::int64_t>(history.size())
                          ? history[static_cast<std::size_t>(tail)]
                          : 0);
      }
      worker_->draft_extend_for_prefill(ids);
    }
    std::vector<bool> middle_chunk(prefill_rows);
    for (std::size_t row = 0; row < prefill_rows; ++row)
      middle_chunk[row] = original.prefix_lens[row] + original.extend_lens[row] <
                          original.reqs[row]->sequence_length();
    // Decode result processing of the rows this epoch decoded.
    if (!decode_reqs.empty() && !speculative_batch)
      complete_decode_rows(step_decode_reqs, decode_plan,
                           ScheduleBatch{.reqs = decode_reqs});
    SchedulerOutputBatch completed;
    switch (original.forward_mode) {
    case ForwardMode::EXTEND:
      completed = scheduler_->complete_prefill(original, prefill_results);
      break;
    case ForwardMode::DECODE:
      // A step of riders alone completes no scheduler batch.
      if (!original.reqs.empty())
        completed = scheduler_->complete_decode(original, decode_results);
      break;
    case ForwardMode::MIXED:
      completed = scheduler_->complete_mixed(original, prefill_results,
                                             decode_results);
      break;
    case ForwardMode::IDLE:
      throw std::logic_error("scheduler returned an idle batch");
    }
    // A middle chunk donates its checkpoint before the next chunk is
    // scheduled; a completed prompt's cache_unfinished_req is processed
    // with this batch's results, after the next batch is prepared.
    for (std::size_t row = 0; row < prefill_rows; ++row) {
      const ReqPtr &req = original.reqs[row];
      Runtime &runtime = runtimes_.at(req->rid);
      // A row that inserts nothing still frees its out-of-window SWA slots
      // (cache_unfinished) at the same points.
      if (req->finished() || !runtime.admitted ||
          (!runtime.cacheable && !cache_->has_swa()))
        continue;
      // FULL+SWA whole-round workers must cache their finished prompt
      // before the first round, while the FULL+SWA
      // row still describes the prompt.  Deferring this insertion until
      // the first round has advanced the row lets cache_unfinished_req
      // remap/free the prompt window against speculative allocations and
      // can desynchronise the draft from the target. Other workers keep the
      // overlap ordering: the first verify consumes fresh prompt KV before
      // checkpoint insertion can replace a shared prefix with canonical cached
      // KV from an earlier prefill. Those values can differ numerically with
      // the earlier prefill's batch shape.
      if (middle_chunk[row] && original.prefill_merged)
        continue; // Stashed before the following chunk was prepared.
      if (middle_chunk[row] ||
          (rounds_ && info_.sliding_window_size.has_value()))
        cache_unfinished(runtime);
      else
        pending_results_.push_back({req->rid, false, {}, {}, false});
    }
    if (!original.reqs.empty()) {
      // Deferred extends overlap the next batch's launch; credit each request
      // only the non-overlapping window so prefill_seconds never exceeds
      // elapsed wall time across chunked prefills.
      const auto batch_end = Clock::now();
      const double inv_batch_size =
          1.0 / static_cast<double>(original.reqs.size());
      for (std::size_t row = 0; row < original.reqs.size(); ++row) {
        Runtime &runtime = runtimes_.at(original.reqs[row]->rid);
        const auto window_begin =
            runtime.last_model_end
                ? std::max(c.model_begin, *runtime.last_model_end)
                : c.model_begin;
        const double row_seconds =
            batch_end > window_begin
                ? std::chrono::duration<double>(batch_end - window_begin)
                          .count() *
                      inv_batch_size
                : 0.0;
        if (!runtime.last_model_end || batch_end > *runtime.last_model_end)
          runtime.last_model_end = batch_end;
        if (row < original.num_prefill_reqs) {
          runtime.prefill_seconds += row_seconds;
        } else {
          runtime.decode_seconds += row_seconds;
        }
      }
    }
    std::int64_t generated = original.reqs.size();
    if (speculative_batch) {
      generated = c.spec_generated_tokens + spec_log_accept_tokens_ - accept_before;
    }
    finish_step(c.step_stats, original.reqs.size(), generated);
    append_output(result.scheduler_output, std::move(completed));
  }

  EpochResult
  execute_epoch(const scheduler_ipc::SchedulerStep &step,
                const PlanReady &plan_ready) {
    scheduler_ipc::validate(step);
    if (has_epoch_ && step.epoch <= last_epoch_) {
      throw std::invalid_argument(
          "scheduler epochs must increase monotonically");
    }
    has_epoch_ = true;
    last_epoch_ = step.epoch;
    EpochResult result;
    result.epoch = step.epoch;
    result.metrics.epoch = step.epoch;
    // HiCache events: all ranks retire the same ready prefix before resource
    // snapshots or rank-local admission/overlap decisions. Feature-off trees
    // return immediately without querying events or entering a collective.
    if (auto *tree = cache_->tree()) {
      const auto held = tree->cache_controller()
          ? std::optional<ResourceObservation>(observe_resources()) : std::nullopt;
      tree->check_hicache_events();
      process_storage_prefetch_retries();
      // HiCache admission reopening: a retired write-through lock gives device
      // memory back, so a request the last pass refused for memory is tried
      // again. Otherwise admission reopens only when a request leaves: ingress
      // reaches the next pass before a just-submitted backup finishes, and the
      // refused request would wait for a running request to finish.
      if (held && memory_returned(*held, observe_resources()))
        scheduler_->cache_memory_returned();
    }
    result.metrics.resources_before = observe_resources();
    capture_high_water(result.metrics);
    if (dp_attn_ && std::any_of(step.inputs.begin(), step.inputs.end(), [](const auto& input) {
          return std::holds_alternative<scheduler_ipc::Shutdown>(input);
        })) {
      std::optional<ScheduleBatch> idle;
      result.should_exit = dp_attn_->prepare_mlp_sync_batch(idle, true).any_shutting_down;
      return result;
    }
    get_ready_grammar_requests();
    for (const std::string &rid : refused_)
      result.scheduler_output.events.push_back(
          {rid, {}, runtimes_.at(rid).req->finished_reason});
    refused_.clear();

    bool collected_ready_step = false;
    // Requests of the pending extend or of the step collected below finish
    // by length; their KV is released with its result, after the next batch
    // is planned.
    bool finishing_inflight = false;
    bool following_prefill_launched = false;
    std::size_t applied_releases = 0;
    const auto unapplied_releases = [&] {
      return std::span<const ResourceRelease>(result.scheduler_output.releases)
          .subspan(applied_releases);
    };
    std::optional<NextBatchPlan> overlap_prefill;
    bool prefill_checked = false;
    const auto complete_previous_decode = [&] {
      if (!overlap_prefill) return;
      if (pending_decode_)
        complete_pending_decode(result);
      else if (pending_speculative_)
        complete_pending(result);
      else
        return;
      applied_releases = result.scheduler_output.releases.size();
    };
    const auto complete_previous_extend = [&] {
      if (!pending_extend_ || pending_extend_->launch_epoch == step.epoch) return;
      // event_loop_overlap's process_batch_result of the extend launched in
      // the previous epoch: its tokens are ready once the forward completes.
      BatchCompletion completion = std::move(*pending_extend_);
      pending_extend_.reset();
      const ScheduleBatch extended = completion.original;
      const auto first_release = result.scheduler_output.releases.size();
      try {
        result.metrics.model_seconds =
            std::chrono::duration<double>(Clock::now() - completion.model_begin).count();
        trace_batch_phase("prefill_collect_begin", completion.launch_epoch, extended, tp_rank_);
        complete_batch(completion, result);
        trace_batch_phase("prefill_collect_end", completion.launch_epoch, extended, tp_rank_);
      } catch (const std::exception &error) {
        std::cerr << "request batch epoch " << completion.launch_epoch
                  << " failed: " << error.what() << '\n';
        append_output(result.scheduler_output, fail_batch(extended, error.what()));
      } catch (...) {
        std::cerr << "request batch epoch " << completion.launch_epoch
                  << " failed with a non-standard exception\n";
        append_output(result.scheduler_output,
                      fail_batch(extended, "batch execution failed with non-standard exception"));
      }
      const std::vector<ResourceRelease> releases(
          result.scheduler_output.releases.begin() + first_release,
          result.scheduler_output.releases.end());
      if (following_prefill_launched)
        apply_releases(releases);
      else
        apply_forward_releases(releases, extended.reqs);
      applied_releases = result.scheduler_output.releases.size();
      collected_ready_step = true;
    };
    // A pending chunk abort is processed before a continuation can launch.
    if (pending_extend_ && std::any_of(pending_extend_->original.reqs.begin(),
                                     pending_extend_->original.reqs.end(),
                                     [](const auto &req) { return req->abort_pending; }))
      complete_previous_extend();
    // SGLANG_DISABLE_OVERLAP_AFTER_PREFILL (--disable-overlap-after-prefill): a
    // prefill's result is processed before the next batch is scheduled, and its
    // first tokens return now rather than behind the next launch. A batch of
    // middle chunks alone has no token to return and keeps the overlapped
    // launch, without the device wait. A mixed batch is an extend batch here too:
    // the decision precedes the mixed-chunk collection below.
    const bool prefill_result_early =
        pending_extend_ && schedule_.disable_overlap_after_prefill && !dp_attn_ &&
        !pending_speculative_ && !pending_decode_ &&
        pending_extend_->launch_epoch != step.epoch &&
        returns_prefill_tokens(pending_extend_->original);
    if (prefill_result_early)
      complete_previous_extend();
    // With mixed chunk the next plan may mix the pending batch's rows as
    // decode rows, whose inputs are its unprocessed tokens: collect it before
    // planning. Without an early result, its results still return after the
    // next launch.
    if (pending_extend_ && scheduler_->config().enable_mixed_prefill_decode)
      complete_previous_extend();
    if (pending_extend_) {
      // The last batch is merged and its middle chunks stashed before planning;
      // the result is processed after the next launch. Keep the result handle
      // live while admission observes its ownership.
      finishing_inflight |=
          !scheduler_->merge_last_batch(pending_extend_->original).empty();
      const auto &batch = pending_extend_->original;
      for (std::size_t row = 0; row < batch.num_prefill_reqs; ++row) {
        const auto &req = batch.reqs[row];
        if (batch.prefix_lens[row] + batch.extend_lens[row] < req->sequence_length()) {
          auto &runtime = runtimes_.at(req->rid);
          if (!req->finished() && runtime.admitted &&
              (runtime.cacheable || cache_->has_swa()))
            cache_unfinished(runtime);
        }
      }
    }
    // Prefill admission is checked before the previous verify is processed.
    // With L3 attached, waiting requests can all be held on prefetch. In that
    // case the queued verify should still feed the next decode on device.
    if (pending_speculative_ && !pending_speculative_->batch.empty() &&
        !dp_attn_ && storage_tree() && !scheduler_->waiting_queue().empty() &&
        !scheduler_->config().enable_mixed_prefill_decode &&
        !scheduler_->config().enable_priority_preemption &&
        !scheduler_->prefill_deferred() &&
        !prefill_admission_blocked(pending_speculative_->admission_batch,
                                   scheduler_->config())) {
      auto prefill = scheduler_->get_new_batch_prefill(result.metrics.resources_before);
      if (prefill.batch_to_run) {
        overlap_prefill = std::move(prefill);
      } else {
        apply_releases(prefill.releases);
        append_output(result.scheduler_output, std::move(prefill.output));
        result.scheduler_output.releases.insert(
            result.scheduler_output.releases.end(), prefill.releases.begin(),
            prefill.releases.end());
        applied_releases = result.scheduler_output.releases.size();
        prefill_checked = true;
      }
    }
    if (pending_speculative_ && !overlap_prefill) {
      ScheduleBatch next_batch = pending_speculative_->batch;
      const auto finishing = scheduler_->filter_finishing_inflight(pending_speculative_->batch);
      next_batch.filter_finished(finishing);
      if (!finishing.empty() && tp_rank_ == 0 &&
          std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr)
        write_trace("overlap_length_filtered speculative rows=" +
                    std::to_string(finishing.size()) + " epoch=" +
                    std::to_string(last_epoch_) + "\n");
      bool relay = can_overlap_pending(next_batch, prefill_checked) &&
                   !may_all_finish_inflight(next_batch);
      if (relay && spec_dp_) {
        // This shard has no prefill candidate. Peers plan normally and
        // participate in the same prefill-first exchange before decode.
        scheduler_->skip_prefill_delayer_pass();
        if (sync_speculative_prefill_candidate(nullptr)) {
          if (spec_dp_gate_->info.any_shutting_down) {
            result.should_exit = true;
            return result;
          }
          overlap_prefill.emplace();
          overlap_prefill->dp_peer_prefill = true;
          relay = false;
        } else if (!sync_speculative_step(&next_batch, plan_ready, step.epoch, result)) {
          return result;
        }
      }
      if (relay &&
          execute_overlapped(step, plan_ready, result, next_batch)) {
        const auto states = result_states(result.scheduler_output);
        result.result_digest = batch_result_digest(
            step.epoch, result.scheduler_output, states);
        apply_releases(unapplied_releases());
        observe_after_epoch(result.metrics);
        result.token_output = make_wire_output(result.scheduler_output,
                                               step.epoch, result.plan_digest);
        erase_terminal(result.scheduler_output);
        return result;
      }
      complete_pending(result);
      collected_ready_step = true;
      finishing_inflight |= !finishing.empty();
    }
    if (pending_decode_) {
      ScheduleBatch next_batch = pending_decode_->batch;
      const auto finishing = scheduler_->filter_finishing_inflight(pending_decode_->batch);
      next_batch.filter_finished(finishing);
      if (!finishing.empty() && tp_rank_ == 0 &&
          std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr)
        write_trace("overlap_length_filtered decode rows=" +
                    std::to_string(finishing.size()) + " epoch=" +
                    std::to_string(last_epoch_) + "\n");
      if (can_overlap_decode(next_batch) &&
          execute_overlapped_decode(step, plan_ready, result, next_batch)) {
        const auto states = result_states(result.scheduler_output);
        result.result_digest = batch_result_digest(
            step.epoch, result.scheduler_output, states);
        apply_releases(result.scheduler_output.releases);
        observe_after_epoch(result.metrics);
        result.token_output = make_wire_output(result.scheduler_output,
                                               step.epoch, result.plan_digest);
        erase_terminal(result.scheduler_output);
        return result;
      }
      prefill_checked = !scheduler_->config().enable_mixed_prefill_decode &&
                        !scheduler_->prefill_deferred();
      auto prefill = scheduler_->get_new_batch_prefill(result.metrics.resources_before);
      if (prefill.batch_to_run) {
        overlap_prefill = std::move(prefill);
      } else {
        apply_releases(prefill.releases);
        append_output(result.scheduler_output, std::move(prefill.output));
        result.scheduler_output.releases.insert(
            result.scheduler_output.releases.end(), prefill.releases.begin(),
            prefill.releases.end());
        complete_pending_decode(result);
        collected_ready_step = true;
        finishing_inflight |= !finishing.empty();
      }
    }

    // The ready results are returned after the next batch is launched
    // (event_loop_overlap: run_batch, then process_batch_result of the last
    // batch): an extend batch then completes in the next epoch.
    const bool ready_after_launch = collected_ready_step &&
                                    !result.scheduler_output.events.empty() &&
                                    overlaps_extend_launch() && !prefill_result_early;
    if (collected_ready_step && !result.scheduler_output.events.empty() &&
        !ready_after_launch) {
      // A batch whose launch does not overlap the previous result: return
      // the ready predecessor through rank consensus before starting that
      // forward in the next IPC epoch, rather than holding tokens behind it.
      process_pending_results();
      if (consensus_digests())
        result.plan_digest = batch_plan_digest(step.epoch, std::nullopt, {},
                                               current_graph_state());
      const auto states = result_states(result.scheduler_output);
      result.result_digest =
          batch_result_digest(step.epoch, result.scheduler_output, states);
      // complete_pending[_decode] already applied these releases through
      // apply_forward_releases. Applying them again would clear a terminal
      // rider's cache row before its following forward consumes the KV.
      // Publication carries release metadata; it does not release twice.
      observe_after_epoch(result.metrics);
      result.token_output = make_wire_output(result.scheduler_output,
                                             step.epoch, result.plan_digest);
      erase_terminal(result.scheduler_output);
      if (tp_rank_ == 0 &&
          (std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr ||
           std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr))
        write_trace("ready_output_yield epoch=" + std::to_string(step.epoch) + "\n");
      return result;
    }

    // The releases of the results completed above were applied there
    // (apply_forward_releases); the paths below apply only the later ones,
    // so a terminal rider's cache row is not released a second time.
    applied_releases = result.scheduler_output.releases.size();
    const auto scheduling_begin = Clock::now();
    NextBatchPlan plan = overlap_prefill
        ? std::move(*overlap_prefill)
        : scheduler_->get_next_batch_to_run(
              result.metrics.resources_before,
              prefill_checked ? PlanScope::kDecodeOnly : PlanScope::kAll,
              finishing_inflight);
    if (spec_dp_ && spec_dp_gate_ && spec_dp_gate_->info.any_shutting_down) {
      result.should_exit = true;
      return result;
    }
    for (const ResourceRelease &release : plan.releases) {
      const auto found = runtimes_.find(release.rid);
      if (found != runtimes_.end() && found->second.req &&
          found->second.req->retracted_stain &&
          !found->second.req->finished()) {
        ++result.metrics.preemption_count;
      }
    }
    apply_releases(plan.releases);
    append_output(result.scheduler_output, std::move(plan.output));
    result.scheduler_output.releases.insert(
        result.scheduler_output.releases.end(), plan.releases.begin(),
        plan.releases.end());
    result.metrics.scheduling_seconds =
        std::chrono::duration<double>(Clock::now() - scheduling_begin).count();

    std::optional<DecodeInput> decode_input;
    if (plan.batch_to_run)
      decode_input = prefill_decode_input(*plan.batch_to_run);
    if ((!plan.batch_to_run || plan.batch_to_run->forward_mode != ForwardMode::EXTEND) &&
        !decode_input) {
      complete_previous_extend();
      // A row that result finished cannot stay an ordinary row of the decode
      // planned before the result (a rider rejoins it as a rider): drop it,
      // and the decode if it was alone, or the scheduler keeps that decode
      // in flight forever and never plans again.
      if (plan.batch_to_run &&
          scheduler_->drop_finished_planned_decode_rows(*plan.batch_to_run))
        plan.batch_to_run.reset();
    }

    // The riders ride an ordinary decode batch, or a decode step of their own
    // when the scheduler has nothing to run; any other batch releases them
    // first.
    const auto is_speculative = [this](const ScheduleBatch &batch) {
      return batch.forward_mode == ForwardMode::DECODE && !batch.reqs.empty() &&
             (rounds_ || info_.speculative.kind == TpModelWorker::Info::Speculative::Kind::kStep) &&
             std::all_of(batch.reqs.begin(), batch.reqs.end(),
                         [this](const ReqPtr &req) { return speculative_eligible(req); });
    };
    // A step of riders alone would only be a leftover forward of requests that
    // already finished, delaying the next arrival behind it: release them
    // instead. Attention-DP shards keep it for their peers' collectives.
    if (!plan.batch_to_run && !riders_.empty() && !dp_attn_ && !spec_dp_)
      finish_ride();
    // Riders ride ordinary decode steps and whole EAGLE rounds (as zombie
    // rows); a step-based speculative batch releases them.
    const bool ride =
        !riders_.empty() &&
        (!plan.batch_to_run ||
         (plan.batch_to_run->forward_mode == ForwardMode::DECODE &&
          (rounds_ || !is_speculative(*plan.batch_to_run))));
    if (!riders_.empty() && !ride)
      finish_ride();

    if (!plan.batch_to_run && !ride) {
      // Idle batch: a locally empty shard must still run the shared MLP when
      // another shard has tokens. Globally idle remains a no-op.
      if (dp_attn_) {
        std::optional<ScheduleBatch> idle;
        if (spec_dp_ && !plan.dp_peer_prefill) {
          if (!sync_speculative_step(nullptr, plan_ready, step.epoch, result)) return result;
        } else {
          if (spec_dp_) {
            dp_attn_->apply(spec_dp_gate_->info, spec_dp_gate_->local, idle);
          } else if (dp_attn_->prepare_mlp_sync_batch(idle).any_shutting_down) {
            result.should_exit = true;
            return result;
          }
          if (idle) {
            invoke_plan_ready(plan_ready, step.epoch, result.plan_digest, [] {});
            ForwardBatch forward = ForwardBatch::init_new(*idle, device_);
            worker_->set_hicache_consumer(idle->hicache_consumer_index);
            const auto output = worker_->forward(forward);
            if (output.can_run_graph) note_dp_decode_graph(*idle, result.metrics);
            result.model_batch = std::move(idle);
            if (dp_draft_prefill_sync_) run_dp_draft_prefill({});
          }
        }
      }
      process_pending_results();
      if (consensus_digests())
        result.plan_digest = batch_plan_digest(step.epoch, std::nullopt, {},
                                                    current_graph_state());
      const auto states = result_states(result.scheduler_output);
      result.result_digest =
          batch_result_digest(step.epoch, result.scheduler_output, states);
      apply_releases(unapplied_releases());
      observe_after_epoch(result.metrics);
      result.token_output = make_wire_output(result.scheduler_output,
                                             step.epoch, result.plan_digest);
      erase_terminal(result.scheduler_output);
      return result;
    }

    ScheduleBatch rider_batch;
    rider_batch.forward_mode = ForwardMode::DECODE;
    const ScheduleBatch original = plan.batch_to_run ? *plan.batch_to_run : rider_batch;
    if (enable_metrics_ && original.num_prefill_reqs != 0) {
      PrefillStats stats;
      for (std::size_t row = 0; row < original.num_prefill_reqs; ++row) {
        const auto prefix = original.prefix_lens.at(row);
        const auto input = original.extend_lens.at(row);
        stats.log_input_tokens += input;
        stats.log_hit_tokens += prefix;
        if (original.reqs[row]->retracted_stain) {
          stats.reprocessed_log_input_tokens += input;
          stats.reprocessed_log_hit_tokens += prefix;
        } else stats.log_device_hit_tokens += prefix;
      }
      metrics_reporter_.report_prefill_stats(stats,
          std::chrono::duration<double>(Clock::now().time_since_epoch()).count());
    }
    if (original.num_prefill_reqs != 0 && tp_rank_ == 0 &&
        std::getenv("QVAC_GRID_SCHEDULER_TRACE") != nullptr) {
      std::ostringstream line;
      line << "scheduler_prefill epoch=" << step.epoch
                << " time_ns=" << std::chrono::duration_cast<std::chrono::nanoseconds>(
                       Clock::now().time_since_epoch()).count()
                << " policy=" << schedule_.schedule_policy
                << " overlap=" << !schedule_.disable_overlap_schedule
                << " rows=" << original.num_prefill_reqs
                << " tokens=" << original.compute_extend_num_tokens()
                << " waiting=" << scheduler_->waiting_queue().size();
      for (std::size_t row = 0; row < original.num_prefill_reqs; ++row)
        line << " [" << original.reqs[row]->rid
             << ":" << original.prefix_lens[row]
             << "+" << original.extend_lens[row] << "]";
      line << '\n';
      write_trace(line.str());
    }
    if (original.num_prefill_reqs != 0 && tp_rank_ == 0 &&
        (std::getenv("QVAC_GRID_SPECULATIVE_TRACE") != nullptr ||
         std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr))
      write_trace("prefill_launch epoch=" + std::to_string(step.epoch) + "\n");
    result.mode = original.forward_mode;
    result.metrics.mode = original.forward_mode;
    result.metrics.request_count = original.reqs.size();
    if (original.forward_mode == ForwardMode::MIXED) {
      result.metrics.mixed_epochs = 1;
      result.metrics.mixed_prefill_rows = original.num_prefill_reqs;
      result.metrics.mixed_decode_rows =
          original.reqs.size() - original.num_prefill_reqs;
    }
    DecodeGraphPlan graph_plan = current_graph_state();
    // The batch's cache preparation: prepare_for_extend of the prefill rows,
    // then prepare_for_decode (or the verify allocation) of the decode rows.
    const std::size_t prefill_rows =
        original.forward_mode == ForwardMode::DECODE
            ? 0
            : original.num_prefill_reqs;
    const std::vector<ReqPtr> decode_reqs(
        original.reqs.begin() + static_cast<std::ptrdiff_t>(prefill_rows),
        original.reqs.end());
    // A step of riders alone is a round when the worker runs rounds.
    const bool speculative_batch =
        is_speculative(original) || (rounds_ && ride && original.reqs.empty());
    // The step's rows: the batch's, with the riders in their running-batch
    // places among its decode rows.
    const std::vector<ReqPtr> step_decode_reqs =
        ride ? with_riders(decode_reqs) : decode_reqs;
    ScheduleBatch stepped = original;
    if (ride) {
      stepped.reqs = step_decode_reqs;
      result.metrics.request_count = stepped.reqs.size();
    }
    HybridExtendPlan extend_plan;
    HybridDecodePlan decode_plan;
    HybridVerifyPlan verify_plan;
    bool ownership_committed = false;
    try {
      if (prefill_rows != 0) {
        std::vector<HybridExtendRow> rows;
        for (std::size_t row = 0; row < prefill_rows; ++row) {
          admit(original.reqs[row], result.metrics);
          rows.push_back({&runtimes_.at(original.reqs[row]->rid).cache,
                          original.prefix_lens.at(row),
                          original.extend_lens.at(row)});
        }
        // prepare_extend executes deferred recurrent COW on this stream.
        // Select this batch's H2D events before any source checkpoint read,
        // including device hits materialized by an earlier admission row.
        worker_->set_hicache_consumer(original.hicache_consumer_index);
        extend_plan = cache_->prepare_extend(rows);
        place(std::vector<ReqPtr>(original.reqs.begin(),
                                  original.reqs.begin() + static_cast<std::ptrdiff_t>(prefill_rows)),
              std::span<const std::int64_t>(original.prefix_lens.data(), prefill_rows));
        sync_kv_mapping();
      }
      if (!step_decode_reqs.empty()) {
        if (speculative_batch) {
          verify_plan = prepare_verify(rounds_ ? step_decode_reqs : decode_reqs);
        } else {
          decode_plan = prepare_decode(step_decode_reqs);
          // A rider's state is not tracked: its results are not processed.
          for (std::size_t row = 0; row < step_decode_reqs.size(); ++row)
            if (is_rider(step_decode_reqs[row]->rid))
              decode_plan.track_mask[row] = false;
        }
      }
      capture_high_water(result.metrics);

      auto committed_views = views_for(stepped);
      if (decode_input) {
        for (auto &view : committed_views) {
          const auto sampled = std::find_if(pending_extend_->sample_reqs.begin(),
              pending_extend_->sample_reqs.end(),
              [&](const auto &req) { return req->rid == view.rid; });
          if (sampled != pending_extend_->sample_reqs.end()) {
            view.input_future_epoch = pending_extend_->launch_epoch;
            view.input_future_row = sampled - pending_extend_->sample_reqs.begin();
          }
        }
      }
      graph_plan = decode_graph_plan(cuda_graph_enabled_,
                                          worker_->decode_cuda_graph_state(),
                                          stepped, committed_views);
      if (speculative_batch || dp_attn_) {
        // DP admission follows the global MLP-sync vote, not a shard-local
        // bucket/consensus plan. The existing runner selects the common bucket.
        graph_plan.execution_kind = DecodeGraphExecutionKind::Eager;
        graph_plan.graph_key = {};
        graph_plan.graph_captured = false;
      }
      if (consensus_digests())
        result.plan_digest = batch_plan_digest(step.epoch, stepped,
                                               committed_views, graph_plan);
      ownership_committed = true;
    } catch (const std::exception &error) {
      if (dp_attn_) throw;
      if (consensus_digests() && result.plan_digest.empty()) {
        const auto failed_views = views_for(original, true);
        result.plan_digest = batch_plan_digest(step.epoch, original,
                                                    failed_views, graph_plan);
      }
      append_output(result.scheduler_output,
                    fail_batch(original, error.what()));
    } catch (...) {
      if (dp_attn_) throw;
      if (consensus_digests() && result.plan_digest.empty()) {
        const auto failed_views = views_for(original, true);
        result.plan_digest = batch_plan_digest(step.epoch, original,
                                                    failed_views, graph_plan);
      }
      append_output(result.scheduler_output,
                    fail_batch(original, "runtime ownership commit failed with "
                                         "non-standard exception"));
    }
    if (!ownership_committed) {
      complete_previous_decode();
      complete_previous_extend();
      process_pending_results();
      const auto states = result_states(result.scheduler_output, &original);
      result.result_digest =
          batch_result_digest(step.epoch, result.scheduler_output, states);
      if (ride)
        finish_ride();
      apply_releases(unapplied_releases());
      observe_after_epoch(result.metrics);
      result.token_output = make_wire_output(result.scheduler_output,
                                             step.epoch, result.plan_digest);
      erase_terminal(result.scheduler_output);
      return result;
    }

    invoke_plan_ready(
        plan_ready, step.epoch, result.plan_digest,
        [this, &original]() { abort_consensus_batch(original); });

    try {
      const auto model_begin = Clock::now();
      const ScheduleBatch &main = stepped;
      trace_batch_phase("forward_begin", step.epoch, main, tp_rank_);
      const auto step_stats = start_step(original);
      const auto accept_before = spec_log_accept_tokens_;

      std::unordered_map<std::string, at::Tensor> logits_by_request;
      std::optional<at::Tensor> direct_batch_logits;
      std::vector<std::string> direct_batch_rids;
      bool direct_batch_disqualified = false;
      std::unordered_map<std::string, SpeculativeModelOutput>
          speculative_decodes;
      std::unordered_map<std::string, PendingDraftExtend> draft_extends;
      // The sampled tokens of a decode run through the model's decode step.
      std::unordered_map<std::string, SampledToken> stepped_tokens;
      // The results of the rows an EAGLE round decoded (riders excluded).
      std::unordered_map<std::string, DecodeResult> round_results;
      bool pending_launched = false;
      if (!main.empty()) {
        worker_->set_hicache_consumer(main.hicache_consumer_index);
        if (speculative_batch && rounds_) {
          // One whole EAGLE round of the batch's rows, riders included.
          round_results = run_round(main.reqs, verify_plan, result.metrics);
        } else if (speculative_batch) {
          if (spec_dp_ && !sync_speculative_step(&main, plan_ready, step.epoch, result))
            return result;
          if (!schedule_.disable_overlap_schedule &&
              static_cast<std::int64_t>(main.reqs.size()) <=
              worker_->max_speculative_step_batch()) {
            // Launch and keep the step pending: the next epoch overlaps its
            // collection with the following launch.
            std::optional<SpeculativeStep> launched =
                launch_speculative(main, verify_plan);
            if (launched) {
              pending_speculative_ = PendingSpeculative{
                  std::move(*launched), main.reqs, original, verify_plan,
                  scheduler_->running_batch(), step_stats};
              pending_launched = true;
            } else {
              for (const ReqPtr &req : main.reqs)
                speculative_decodes.emplace(
                    req->rid, SpeculativeModelOutput{{}, 0, false, false, true});
            }
          } else {
            std::vector<SpeculativeModelOutput> outputs;
            auto launched = launch_speculative(main, verify_plan);
            outputs = launched ? worker_->collect_speculative_step(*launched, collect_requests(main.reqs))
                : std::vector<SpeculativeModelOutput>(main.reqs.size(),
                      SpeculativeModelOutput{{}, 0, false, false, true});
            if (outputs.size() != main.reqs.size())
              throw std::logic_error(
                  "speculative output rows do not match execution batch");
            complete_verify_rows(main.reqs, verify_plan, outputs);
            for (std::size_t row = 0; row < main.reqs.size(); ++row)
              speculative_decodes.emplace(main.reqs[row]->rid,
                                          std::move(outputs[row]));
          }
        } else if (const auto launch = launch_overlapped_decode(
                       main, original, graph_plan, decode_plan, step_stats, result.metrics,
                       decode_input ? &*decode_input : nullptr);
                   launch != OverlapLaunch::kNone) {
          if (launch == OverlapLaunch::kExit) {
            result.should_exit = true;
            return result;
          }
          // Launched and kept pending: the next epoch overlaps its
          // collection with the following launch.
          pending_launched = true;
        } else {
          if (decode_input)
            throw std::logic_error("placed device-input decode could not launch");
          std::vector<ScheduleBatch> model_batches =
              model_execution_batches(main);
          for (const ScheduleBatch &model_batch : model_batches) {
            const auto views = views_for(model_batch);
            ScheduleBatch translated =
                prepare_forward_inputs(model_batch, views, info_.vocab_size);
            // Mamba state tracking: the prefill rows' extend checkpoints.
            if (model_batch.forward_mode != ForwardMode::DECODE) {
              std::vector<std::int64_t> track_indices, track_seqlens;
              std::vector<bool> track_mask;
              for (std::size_t row = 0; row < model_batch.reqs.size(); ++row) {
                const bool prefill = row < model_batch.num_prefill_reqs;
                const std::int64_t seqlen =
                    prefill ? extend_plan.track_seqlens.at(row) : -1;
                track_indices.push_back(
                    prefill ? extend_plan.track_slots.at(row) : 0);
                track_seqlens.push_back(seqlen);
                track_mask.push_back(seqlen >= 0);
              }
              translated.mamba_track_indices = std::move(track_indices);
              translated.mamba_track_mask = std::move(track_mask);
              translated.mamba_track_seqlens = std::move(track_seqlens);
            }
            const bool graph_selected =
                graph_plan.execution_kind != DecodeGraphExecutionKind::Eager;
            if (graph_selected) {
              if (model_batches.size() != 1 ||
                  model_batch.forward_mode != ForwardMode::DECODE ||
                  model_batch.num_prefill_reqs != 0 ||
                  translated.input_ids.size() != model_batch.reqs.size() ||
                  !translated.positions ||
                  translated.positions->size() != model_batch.reqs.size()) {
                throw std::logic_error("consensus-approved decode graph plan "
                                       "changed before model");
              }
              translated.can_run_decode_cuda_graph = true;
              translated.decode_cuda_graph_token_width =
                  graph_plan.graph_key.token_width;
              translated.decode_cuda_graph_bucket_size =
                  graph_plan.graph_key.batch_size;
              translated.decode_cuda_graph_generation =
                  graph_plan.graph_generation;
              translated.decode_cuda_graph_captured = graph_plan.graph_captured;
            }
            // Draft extend for prefill: in MTP mode every prefill row's tokens
            // also run through the draft layer, so its KV at the target's slots
            // is filled for the request and for later prefix hits.
            struct DraftExtendSlice {
              ReqPtr req;
              std::int64_t start = 0;
              std::int64_t offset = 0;
              std::int64_t length = 0;
            };
            std::vector<DraftExtendSlice> speculative_prefill_slices;
            if (info_.speculative_enabled() &&
                info_.speculative.kind == TpModelWorker::Info::Speculative::Kind::kStep &&
                model_batch.forward_mode != ForwardMode::DECODE) {
              std::int64_t offset = 0;
              for (std::size_t row = 0; row < model_batch.reqs.size(); ++row) {
                const std::int64_t length = model_batch.extend_lens[row];
                if (row < model_batch.num_prefill_reqs)
                  speculative_prefill_slices.push_back(
                      {model_batch.reqs[row], model_batch.prefix_lens[row],
                       offset, length});
                offset += length;
              }
            }
            // CaptureHiddenMode.FULL for the EAGLE draft extend.
            if ((!speculative_prefill_slices.empty() &&
                 info_.speculative.prefill_features !=
                     TpModelWorker::Info::Speculative::PrefillFeatures::None) ||
                (rounds_ && model_batch.forward_mode != ForwardMode::DECODE))
              translated.capture_hidden_mode = CaptureHiddenMode::FULL;
            if (info_.engram_history_width > 0 &&
                is_extend_without_speculative(translated.forward_mode)) {
              const bool wide=info_.engram_history_dtype==at::kLong;
              if(!wide && info_.engram_history_dtype!=at::kInt)
                throw std::invalid_argument("Engram history requires int32 or int64 transport");
              std::vector<std::int32_t> predecessors;
              std::vector<std::int64_t> wide_predecessors;
              for (std::size_t row = 0; row < model_batch.reqs.size(); ++row) {
                const auto& tokens = runtimes_.at(model_batch.reqs[row]->rid).token_history;
                if(wide) {
                  const auto history=engram_history_row_wide(tokens,model_batch.prefix_lens.at(row),info_.engram_history_width);
                  wide_predecessors.insert(wide_predecessors.end(),history.begin(),history.end());
                } else {
                  const auto history = engram_history_row(
                      tokens, model_batch.prefix_lens.at(row), info_.engram_history_width);
                  predecessors.insert(predecessors.end(), history.begin(), history.end());
                }
              }
              translated.engram_history = std::make_shared<at::Tensor>(at::empty(
                  {static_cast<std::int64_t>(model_batch.reqs.size()), info_.engram_history_width},
                  at::TensorOptions().dtype(info_.engram_history_dtype).device(at::kCPU)));
              if(wide)std::copy(wide_predecessors.begin(),wide_predecessors.end(),
                               translated.engram_history->data_ptr<std::int64_t>());
              else std::copy(predecessors.begin(), predecessors.end(),
                             translated.engram_history->data_ptr<std::int32_t>());
            }
            if (dp_attn_) {
              translated.has_grammar = std::any_of(
                  model_batch.reqs.begin(), model_batch.reqs.end(), [this](const ReqPtr& req) {
                    return static_cast<bool>(runtimes_.at(req->rid).constraint);
                  });
              std::optional<ScheduleBatch> local{std::move(translated)};
              if (spec_dp_ && spec_dp_gate_->info.is_extend_in_batch) {
                dp_attn_->apply(spec_dp_gate_->info, spec_dp_gate_->local, local);
              } else if (dp_attn_->prepare_mlp_sync_batch(local).any_shutting_down) {
                result.should_exit = true;
                return result;
              }
              if (!spec_dp_) dp_attn_->maybe_convert_decode_to_extend(local);
              translated = std::move(*local);
            }
            ForwardBatch forward = ForwardBatch::init_new(translated, device_);
            worker_->set_hicache_consumer(model_batch.hicache_consumer_index);
            ModelRunnerOutput model_output = worker_->forward(forward);
            if (translated.return_logprob)
              add_input_logprobs(model_batch, translated, model_output.logits_output);
            if (!speculative_prefill_slices.empty()) {
              using Features=TpModelWorker::Info::Speculative::PrefillFeatures;
              const auto features=info_.speculative.prefill_features;
              if(features!=Features::FullRows && features!=Features::ModelInjected && features!=Features::None)
                throw std::logic_error("unsupported speculative prefill feature contract");
              const bool full_rows=features==Features::FullRows;
              if (full_rows && (!model_output.logits_output.hidden_states.defined() ||
                  model_output.logits_output.hidden_states.size(0) !=
                      static_cast<std::int64_t>(translated.input_ids.size()))) {
                throw std::logic_error(
                    "speculative prefill did not return target hidden states");
              }
              for (const DraftExtendSlice &slice : speculative_prefill_slices) {
                PendingDraftExtend extend{
                    slice.start,
                    forward.input_ids.narrow(0, slice.offset, slice.length),
                    forward.positions.narrow(0, slice.offset, slice.length),
                    full_rows ? model_output.logits_output.hidden_states.narrow(
                        0, slice.offset, slice.length) : at::Tensor{}};
                if (full_rows && forward.input_embeds.defined())
                  extend.input_embeds = forward.input_embeds.narrow(0, slice.offset, slice.length);
                if (forward.mrope_positions.defined())
                  extend.mrope_positions =
                      forward.mrope_positions.narrow(1, slice.offset, slice.length);
                const std::int64_t end = slice.start + slice.length;
                const Runtime &runtime = runtimes_.at(slice.req->rid);
                if (end < slice.req->sequence_length()) {
                  // A middle chunk ends on the next prompt token.
                  extend.tail_token = at::full(
                      {1}, runtime.token_history.at(static_cast<std::size_t>(end)),
                      extend.token_ids.options());
                }
                // Final-chunk tails are filled from the device sampler below.
                draft_extends.emplace(slice.req->rid, std::move(extend));
              }
            }
            result.metrics.prefill_forward_calls +=
                model_output.prefill_forward_calls;
            result.metrics.prefill_rows += model_output.prefill_rows;
            result.metrics.prefill_input_tokens +=
                model_output.prefill_input_tokens;
            result.metrics.prefill_rows_in_packed_calls +=
                model_output.prefill_rows_in_packed_calls;
            result.metrics.max_prefill_batch_size =
                std::max(result.metrics.max_prefill_batch_size,
                         model_output.max_prefill_batch_size);
            // The consensus plan covers decode graphs only. ModelRunner also
            // reports breakable prefill replay through can_run_graph.
            if (!dp_attn_ && model_batch.forward_mode == ForwardMode::DECODE &&
                model_output.can_run_graph != graph_selected) {
              throw std::logic_error(
                  "ModelRunner graph dispatch disagrees with consensus plan");
            }
            const at::Tensor batch_logits =
                model_output.logits_output.next_token_logits;
            if (!batch_logits.defined() ||
                batch_logits.size(0) !=
                    static_cast<std::int64_t>(model_batch.reqs.size())) {
              throw std::logic_error(
                  "model logits rows do not match execution batch");
            }
            if (!direct_batch_disqualified && !direct_batch_logits) {
              direct_batch_logits = batch_logits;
              direct_batch_rids.reserve(model_batch.reqs.size());
              for (const ReqPtr &req : model_batch.reqs)
                direct_batch_rids.push_back(req->rid);
            } else {
              direct_batch_disqualified = true;
              direct_batch_logits.reset();
              direct_batch_rids.clear();
            }
            for (std::size_t row = 0; row < model_batch.reqs.size(); ++row) {
              logits_by_request.emplace(
                  model_batch.reqs[row]->rid,
                  batch_logits.select(0, static_cast<std::int64_t>(row)));
            }
            // Prefill replay also reports can_run_graph; only decode/idle
            // steps replay the decode graph counted here.
            if (dp_attn_ && model_output.can_run_graph &&
                (is_decode(translated.forward_mode) || is_idle(translated.forward_mode))) {
              note_dp_decode_graph(translated, result.metrics);
            } else if (graph_selected) {
              const DecodeGraphState graph_state =
                  worker_->decode_cuda_graph_state();
              result.metrics.cuda_graph_used_this_epoch = true;
              result.metrics.cuda_graph_captured_this_epoch =
                  graph_plan.execution_kind == DecodeGraphExecutionKind::Capture;
              result.metrics.concurrent_batch_cuda_graph_used =
                  model_batch.reqs.size() > 1;
              // One rank owns one CUDA graph. The rank-zero value propagated by
              // RuntimeMetrics is therefore a per-rank node count, not a TP
              // sum.
              result.metrics.cuda_graph_nodes =
                  worker_->decode_cuda_graph_node_count(graph_plan.graph_key);
              result.metrics.cuda_graph_capture_count =
                  graph_state.capture_count;
              result.metrics.cuda_graph_replay_count = graph_state.replay_count;
            }
            result.metrics.model_input_tokens +=
                static_cast<std::int64_t>(translated.input_ids.size());
            const std::uint64_t decode_rows =
                model_batch.forward_mode == ForwardMode::DECODE
                    ? static_cast<std::uint64_t>(model_batch.reqs.size())
                    : static_cast<std::uint64_t>(model_batch.reqs.size() -
                                                 model_batch.num_prefill_reqs);
            result.metrics.timed_decode_tokens += decode_rows;
            if (decode_rows >= 2) {
              result.metrics.decode_tokens_batch_ge_2 += decode_rows;
            }
          }
        }
      }
      if (!pending_launched && !speculative_batch && stepped_tokens.empty() &&
          !step_decode_reqs.empty())
        track_decode_rows(step_decode_reqs, decode_plan);
      std::optional<BatchCompletion> completion;
      bool defer_extend = false;
      if (!pending_launched) {
        completion.emplace(BatchCompletion{
            main, original, prefill_rows, decode_reqs, step_decode_reqs,
            speculative_batch, decode_plan, std::move(logits_by_request),
            std::move(direct_batch_logits), std::move(direct_batch_rids),
            std::move(speculative_decodes), std::move(draft_extends),
            std::move(stepped_tokens), std::move(round_results), step.epoch,
            model_begin, step_stats, spec_log_accept_tokens_ - accept_before});
        defer_extend =
            overlaps_extend_launch() && !ride && !speculative_batch &&
            (original.forward_mode == ForwardMode::MIXED ||
             (original.forward_mode == ForwardMode::EXTEND &&
              prefill_rows == original.reqs.size()));
        // Ordinary prefills are sampled inside run_batch, before the
        // predecessor's result is processed.
        // EAGLE's draft extend consumes the device tail in that same launch.
        // Pure prefill rows do not depend on predecessor grammar advancement;
        // a mixed batch's decode rows launch after their predecessor's
        // result was collected (a pending batch completes before any
        // non-extend launch), so their matchers are already advanced.
        if (defer_extend)
          launch_batch_sample(*completion);
      }
      trace_batch_phase("forward_end", step.epoch, main, tp_rank_);
      // event_loop_overlap: the previous batch's results are processed after
      // this batch is launched, so its forward still reads the rows as they
      // were (a re-pointed prefix takes effect from the next step). The
      // riders' results are among them; their ModelRunner sequences end once
      // the step is done.
      if (ride) {
        std::vector<ResourceRelease> releases;
        releases.swap(rider_releases_);
        apply_releases(releases);
      }
      following_prefill_launched = original.forward_mode == ForwardMode::EXTEND ||
                                  (decode_input && pending_launched);
      complete_previous_decode();
      complete_previous_extend();
      process_pending_results();
      if (decode_input && pending_launched) {
        // launch_batch_sample_if_needed: a grammar step samples after its
        // predecessor's result has advanced the matcher.
        if (pending_decode_->delay_sample) {
          const SamplingBatchInfo sampling = decode_sampling_info(
              main.reqs, pending_decode_->step.positions);
          worker_->sample_decode_step(pending_decode_->step, sampling);
        }
        pending_decode_->batch.filter_finished();
      }
      result.metrics.model_seconds =
          std::chrono::duration<double>(Clock::now() - model_begin).count();

      // The scheduler batch as the model worker saw it (riders, already
      // released, are not part of it; a step of riders alone has none).
      ScheduleBatch observed = original;
      // A host-collected prefill result can finish after the next decode
      // was planned, too. Such a row rides that decode and has already
      // released its KV here, just like a device-input terminal row.
      if (observed.forward_mode == ForwardMode::DECODE) observed.filter_finished();
      if (!observed.reqs.empty()) {
        const auto full_views = views_for(observed);
        result.model_batch =
            prepare_forward_inputs(observed, full_views, info_.vocab_size);
        result.model_batch->can_run_decode_cuda_graph =
            dp_attn_ ? result.metrics.cuda_graph_used_this_epoch
                     : graph_plan.execution_kind != DecodeGraphExecutionKind::Eager;
        result.model_batch->decode_cuda_graph_token_width =
            graph_plan.graph_key.token_width;
        result.model_batch->decode_cuda_graph_bucket_size =
            graph_plan.graph_key.batch_size;
        result.model_batch->decode_cuda_graph_generation =
            graph_plan.graph_generation;
        result.model_batch->decode_cuda_graph_captured =
            graph_plan.graph_captured;
      }

      // A launched speculative step completes this batch in a later epoch.
      if (completion) {
        // event_loop_overlap processes an extend batch's result in the next
        // iteration, after launching the batch that follows it: the extend
        // completes in the next epoch, and the results already ready (the
        // previous decode's) return now, after this launch.
        if (defer_extend) {
          if (tp_rank_ == 0 && std::getenv("QVAC_GRID_DECODE_TRACE") != nullptr)
            write_trace("extend_pending epoch=" + std::to_string(step.epoch) + "\n");
          pending_extend_ = std::move(*completion);
        } else {
          complete_batch(*completion, result);
        }
      }
    } catch (const std::exception &error) {
      if (dp_attn_ || graph_plan.execution_kind != DecodeGraphExecutionKind::Eager)
        throw;
      std::cerr << "request batch epoch " << step.epoch
                << " failed: " << error.what() << '\n';
      if (consensus_digests() && result.plan_digest.empty()) {
        const auto failed_views = views_for(original, true);
        result.plan_digest = batch_plan_digest(step.epoch, original,
                                                    failed_views, graph_plan);
      }
      append_output(result.scheduler_output,
                    fail_batch(original, error.what()));
    } catch (...) {
      if (dp_attn_ || graph_plan.execution_kind != DecodeGraphExecutionKind::Eager)
        throw;
      std::cerr << "request batch epoch " << step.epoch
                << " failed with a non-standard exception\n";
      if (consensus_digests() && result.plan_digest.empty()) {
        const auto failed_views = views_for(original, true);
        result.plan_digest = batch_plan_digest(step.epoch, original,
                                                    failed_views, graph_plan);
      }
      append_output(
          result.scheduler_output,
          fail_batch(original,
                     "batch execution failed with non-standard exception"));
    }

    complete_previous_decode();
    complete_previous_extend();
    const auto states = result_states(result.scheduler_output, &original);
    result.result_digest =
        batch_result_digest(step.epoch, result.scheduler_output, states);
    // The riders' step is done; the requests this forward finished ride the
    // next one unless a launched step carries them already.
    if (ride)
      finish_ride();
    apply_forward_releases(unapplied_releases(), stepped.reqs);
    observe_after_epoch(result.metrics);
    result.token_output = make_wire_output(result.scheduler_output, step.epoch,
                                           result.plan_digest);
    erase_terminal(result.scheduler_output);
    return result;
  }

  void set_dp_attention(const ParallelTopology& topology,
                        MLPSyncBatchInfo::Exchange cpu_exchange) {
    if (has_epoch_ || !runtimes_.empty() || dp_attn_)
      throw std::logic_error("DP-attention scheduler must be initialized before requests");
    if (!worker_->supports_dp_attention())
      throw std::invalid_argument("worker has no DP-attention model integration");
    // Incomplete internal integration is never advertised through ServerArgs.
    // Do not silently disable unfinished paths to enable DP.
    if (info_.speculative_enabled()) {
      if (rounds_ || info_.speculative.kind != TpModelWorker::Info::Speculative::Kind::kStep ||
          !worker_->supports_dp_speculation())
        throw std::invalid_argument("this worker has no DP-attention speculative integration");
      spec_dp_ = true;
      // A model-injected draft prefill runs inside the target forward: no
      // separate draft-prefill forward or sync.
      dp_draft_prefill_sync_ = info_.speculative.prefill_features !=
          TpModelWorker::Info::Speculative::PrefillFeatures::ModelInjected;
    }
    // The prefill CUDA-graph vote reads the worker's prefill runner.
    PrefillCudaGraphVote prefill_vote;
    const auto* prefill = prefill_cuda_graph_disabled(schedule_)
        ? nullptr : worker_->prefill_cuda_graph_runner();
    if (prefill) {
      prefill_vote.can_replay_locally = [prefill](const PrefillReplayQuery& query) {
        return prefill->can_replay_locally(query);
      };
      // Prefill graphs implement only the BREAKABLE backend.
      prefill_vote.breakable = true;
    }
    prefill_vote.speculative = info_.speculative_enabled();
    prefill_vote.uses_ssm_state = info_.recurrent_state_capacity > 0;
    // A relay decode step launches from device state and cannot take the
    // decode-to-extend view; it is admitted only when this worker's decode
    // can never vote for that conversion (local_prefill_cuda_graph_vote).
    dp_overlap_decode_ = !schedule_.disable_overlap_schedule &&
        (!prefill_vote.can_replay_locally || !prefill_vote.breakable ||
         prefill_vote.speculative || prefill_vote.uses_ssm_state);
    // One TP CPU group (one round sequence) for the scheduler and the model
    // code it launches; both run on this thread.
    auto tp_cpu = std::make_shared<MLPSyncBatchInfo::Exchange>(std::move(cpu_exchange));
    MLPSyncBatchInfo::Exchange tp_cpu_exchange = [tp_cpu](const MLPSyncBatchRow::Wire& row) {
      return (*tp_cpu)(row);
    };
    worker_->set_dp_attention_cpu_exchange(tp_cpu_exchange);
    // The MLP sync exchange: the TP CPU group with overlap (the device
    // all-gather would queue behind the in-flight forward), else the device
    // group.
    dp_attn_ = std::make_unique<SchedulerDPAttnAdapter>(
        topology,
        schedule_.disable_overlap_schedule ? worker_->dp_attention_device_exchange()
                                           : std::move(tp_cpu_exchange),
        worker_->require_mlp_tp_gather(), decode_cuda_graph_disabled(schedule_),
        std::move(prefill_vote));
    // Under speculation the prefill candidate's sync runs before any decode is
    // planned; any shard's prefill (or a peer's shutdown) stops decode planning
    // for this round on every shard.
    if (spec_dp_)
      scheduler_->set_spec_dp_prefill_gate([this](const ScheduleBatch* prefill) {
        return sync_speculative_prefill_candidate(prefill);
      });
    if (schedule_.enable_prefill_delayer) {
      // Its gather needs one round per scheduling pass on every shard, which
      // only the speculative prefill gate provides.
      if (!spec_dp_)
        throw std::invalid_argument(
            "the prefill delayer requires speculative decoding with attention DP");
      PrefillDelayerConfig delayer;
      delayer.max_delay_passes = schedule_.prefill_delayer_max_delay_passes;
      delayer.token_usage_low_watermark = schedule_.prefill_delayer_token_usage_low_watermark;
      delayer.queue_min_ratio = schedule_.prefill_delayer_queue_min_ratio;
      if (schedule_.prefill_delayer_max_delay_ms)
        delayer.max_delay_ms = *schedule_.prefill_delayer_max_delay_ms;
      delayer.max_wait_ms = schedule_.prefill_delayer_max_wait_ms;
      delayer.lone_wait_ms = schedule_.prefill_delayer_lone_wait_ms;
      if (ingress_activity_)
        delayer.ingress_quiet_since = [activity = ingress_activity_](PrefillDelayer::Clock::time_point now) {
          return activity->quiet_since(now);
        };
      delayer.prefill_max_requests = schedule_.prefill_max_requests;
      delayer.num_dp_ranks = topology.attn_dp_size();
      delayer.attn_dp_enabled = true;
      // It gathers over the MLP sync's exchange.
      MLPSyncBatchInfo::Exchange exchange = schedule_.disable_overlap_schedule
          ? worker_->dp_attention_device_exchange()
          : MLPSyncBatchInfo::Exchange(
                [tp_cpu](const MLPSyncBatchRow::Wire& row) { return (*tp_cpu)(row); });
      scheduler_->set_prefill_delayer(
          delayer,
          [topology, exchange = std::move(exchange)](const PrefillDelayer::Row& local) {
            // One row per TP rank; a DP rank answers through its leader.
            MLPSyncBatchRow::Wire wire{};
            std::copy(local.begin(), local.end(), wire.begin());
            const auto gathered = exchange(wire);
            if (gathered.size() != static_cast<std::size_t>(topology.tp_size()))
              throw std::invalid_argument("the prefill delayer needs one row per TP rank");
            std::vector<PrefillDelayer::Row> rows(
                static_cast<std::size_t>(topology.attn_dp_size()));
            for (std::int64_t dp = 0; dp < topology.attn_dp_size(); ++dp) {
              const auto& row = gathered[static_cast<std::size_t>(topology.scheduler_leader(dp))];
              std::copy_n(row.begin(), rows[static_cast<std::size_t>(dp)].size(),
                          rows[static_cast<std::size_t>(dp)].begin());
            }
            return rows;
          },
          [this] { return max_pool_usage(); },
          [this](const PrefillDelayer::Output& released) {
            trace_prefill_delayer(released, last_epoch_, tp_rank_);
          });
    }
  }

  bool sync_speculative_prefill_candidate(const ScheduleBatch* prefill) {
    auto local = dp_attn_->row(prefill);
    if (prefill && info_.supports_input_logprobs) {
      for (std::size_t i = 0; i < prefill->reqs.size(); ++i) {
        const auto& req = *prefill->reqs[i];
        const auto& runtime = runtimes_.at(req.rid);
        if (!runtime.sampling.return_logprobs) continue;
        const auto length = prefill->extend_lens[i];
        const auto start = prefill_logprob_start(req, prefill->prefix_lens[i], length, runtime.logprob_start);
        local.num_tokens_for_logprob += std::max<std::int64_t>(length - start, 1) - 1;
      }
    }
    spec_dp_gate_ = SpecDpGate{dp_attn_->synchronize(local), local};
    return spec_dp_gate_->info.any_shutting_down || spec_dp_gate_->info.need_idle_batch();
  }

  // Speculation with DP attention: every shard's counts for the step about to
  // launch, synchronized here on every shard. False: a peer shut down.
  [[nodiscard]] bool sync_speculative_step(const ScheduleBatch* decode,
      const PlanReady& plan_ready, std::uint64_t epoch, EpochResult& result) {
    std::vector<std::int64_t> slots;
    if (decode) slots = state_slots_of(decode->reqs);
    const auto local = dp_attn_->row(decode, false,
        !decode || worker_->speculative_draft_cuda_graph_vote(slots));
    const auto info = dp_attn_->synchronize(local);
    if (info.any_shutting_down) {
      result.should_exit = true;
      return false;
    }
    if (!info.need_idle_batch()) return true;
    worker_->set_speculative_dp_step({info.global_num_tokens, info.global_num_tokens_for_logprob,
        info.can_run_decode_cuda_graph, info.can_run_draft_cuda_graph});
    if (!decode) {
      invoke_plan_ready(plan_ready, epoch, result.plan_digest, [] {});
      worker_->set_hicache_consumer(-1);
      (void)worker_->launch_speculative_step({}, speculative_num_draft_tokens_, {}, 0);
    }
    return true;
  }

  // Draft extend on the synchronized prefill round: every shard's draft-prefill
  // tokens and logits rows (one per request). The draft feeds only rows with a
  // tail token, so its counts are exchanged.
  void run_dp_draft_prefill(std::span<const SpeculativePrefillRequest> requests) {
    MLPSyncBatchRow local;
    local.local_forward_mode = requests.empty() ? ForwardMode::IDLE : ForwardMode::EXTEND;
    local.is_extend_in_batch = !requests.empty();
    for (const auto& request : requests) local.num_tokens += request.token_ids.numel();
    local.num_tokens_for_logprob = static_cast<std::int64_t>(requests.size());
    const auto info = dp_attn_->synchronize(local);
    if (!info.need_idle_batch()) return;
    worker_->set_speculative_dp_step({info.global_num_tokens, info.global_num_tokens_for_logprob,
        false, false});
    worker_->extend_speculative_batch(requests);
  }

  // DP attention: the decode batch a relay step synchronizes, as the normal
  // path would prepare it (decode rows carry no logprob/extend metadata).
  [[nodiscard]] std::optional<ScheduleBatch>
  dp_relay_sync_batch(const std::vector<ReqPtr> &rows,
                      std::span<const std::int64_t> positions) const {
    std::optional<ScheduleBatch> batch{std::in_place};
    batch->forward_mode = ForwardMode::DECODE;
    batch->reqs = rows;
    batch->seq_lens.reserve(positions.size());
    for (const auto position : positions) batch->seq_lens.push_back(position + 1);
    batch->has_grammar = std::any_of(rows.begin(), rows.end(), [this](const ReqPtr &req) {
      return static_cast<bool>(runtimes_.at(req->rid).constraint);
    });
    return batch;
  }

  // Records the decode graph an overlapped step replayed.
  void note_overlapped_decode_graph(const DecodeStep &step, const ScheduleBatch *synced,
                                    std::size_t rows, EpochMetrics &metrics) const {
    if (!synced) note_decode_graph(rows, metrics);
    else if (step.can_run_graph) note_dp_decode_graph(*synced, metrics);
  }

  std::unique_ptr<SchedulerDPAttnAdapter> dp_attn_;
  // DP attention with overlap: decode may launch as a relay step.
  bool dp_overlap_decode_ = false;
  // Speculation with DP attention (prefill and decode never mix): the prefill
  // gate's synchronized result for this round.
  bool spec_dp_ = false;
  std::shared_ptr<IngressActivity> ingress_activity_;
  bool dp_draft_prefill_sync_ = false;
  struct SpecDpGate { MLPSyncBatchInfo info; MLPSyncBatchRow local; };
  std::optional<SpecDpGate> spec_dp_gate_;
  std::unique_ptr<TpModelWorker> worker_;
  std::vector<ExternalCorpusReqOutput> corpus_replies_;
  std::unique_ptr<ExternalCorpusManager> external_corpus_manager_;
  const TpModelWorker::Info info_;
  ScheduleArguments schedule_;
  RequestToTokenPool& request_pool_;
  GenerationConfig generation_config_;
  std::vector<std::int64_t> eos_token_ids_;
  std::unique_ptr<BaseGrammarBackend> grammar_backend_;
  GrammarManager grammar_manager_;
  // Decodes output tails for stop strings.
  Tokenizer tokenizer_;
  // model_config.think_end_ids: the reasoning grammar wrapper's terminator.
  std::vector<std::int32_t> think_end_ids_;
  // Decode log state: decode batches so far, tokens and speculative counts
  // since the previous line, and when it was written.
  static constexpr std::uint64_t kDecodeLogInterval = 40;  // --decode-log-interval
  int tp_rank_ = 0;
  bool enable_metrics_ = false;
  std::uint64_t forward_ct_decode_ = 0;
  double load_gen_throughput_ = 0.;
  SchedulerMetricsReporter metrics_reporter_;
  SchedulerStepCounters step_counters_;
  std::uint64_t forward_ct_ = 0;
  bool sched_idled_ = true;
  std::shared_ptr<DeviceTimer> forward_pass_device_timer_;
  double load_spec_accept_length_ = 0., load_spec_accept_rate_ = 0.;
  std::int64_t spec_total_num_accept_tokens_ = 0, spec_total_num_forward_ct_ = 0;
  std::uint64_t decode_log_generated_tokens_ = 0;
  std::int64_t spec_log_accept_tokens_ = 0;
  std::int64_t spec_log_correct_drafts_ = 0;
  std::int64_t spec_log_forward_ct_ = 0;
  // Free KV tokens and recurrent slots when the current retraction began.
  std::int64_t retract_kv_before_ = 0, retract_mamba_before_ = 0;
  Clock::time_point last_decode_stats_tic_ = Clock::now();
  at::Device device_;
  std::int64_t max_sequence_length_;
  std::int64_t max_prefill_tokens_ = 0;
  std::int64_t resolved_chunked_prefill_size_ = 0;
  bool cuda_graph_enabled_ = false;
  std::size_t speculative_num_draft_tokens_ = 0;
  bool deterministic_inference_ = false;
  // SchedulerLoopConfig::speculative_algorithm.
  std::string speculative_algorithm_;
  // A DSpark round worker (kDSparkRound) runs whole rounds: every decode
  // batch speculates, with any sampling setting.
  bool rounds_ = false;
  // The penalizers' device state, one row per request that needs one.
  std::unique_ptr<BatchedPenalizerOrchestrator> penalizers_;
  HiCacheArguments hicache_;
  int hicache_world_size_ = 1;
  bool hicache_initialized_ = false;
  // The storage backend type, fixed once storage attaches (no runtime
  // attach/detach).
  std::string hicache_storage_backend_type_;
  // HiCache storage inputs; rank facts and groups bind at attach.
  HiCacheStorageContext hicache_storage_;
  std::shared_ptr<CustomCpuGroupFactory> custom_cpu_groups_;
  std::unique_ptr<HybridPrefixCache> cache_;
  std::vector<PendingCacheResult> pending_results_;
  // Riders: requests a forward finished that the next batch still carries,
  // because the overlap loop schedules that batch before processing the
  // forward's results. They keep their cache, request slot and ModelRunner
  // sequence, ride the next ordinary decode step (their tokens are dropped) and
  // are released once it launched, or before any other batch. With them: their
  // releases, and the row order of the batch that finished them.
  std::vector<std::string> riders_;
  std::vector<ResourceRelease> rider_releases_;
  std::vector<std::string> rider_order_;
  std::unique_ptr<Scheduler> scheduler_;
  std::unordered_map<std::string, Runtime> runtimes_;
  // A launched, not yet collected speculative step: the rows it runs and the
  // scheduler batch whose completion it owes (a subset of the rows; the rest
  // finished while it was in flight).
  std::optional<PendingSpeculative> pending_speculative_;
  std::optional<PendingDecode> pending_decode_;
  // A launched extend batch whose results the next epoch processes.
  std::optional<BatchCompletion> pending_extend_;
  std::vector<ResourceRelease> deferred_releases_;
  std::vector<std::string> deferred_erasures_;
  // Requests submit() refused; they finish in the next epoch's output.
  std::vector<std::string> refused_;
  // Cumulative metrics rank 0 reports with every output frame.
  WorkerRuntimeMetrics cumulative_metrics_;
  std::uint64_t last_epoch_ = 0;
  bool has_epoch_ = false;

  std::size_t active_request_count() const noexcept { return runtimes_.size(); }

  bool is_fully_idle() const {
    return runtimes_.empty() && !pending_speculative_ && !pending_decode_ &&
           !pending_extend_ &&
           (!cache_->tree() || !cache_->tree()->transfers_in_flight());
  }

  static std::int64_t process_cpu_time_ns() {
    timespec time{};
    if (::clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time) != 0)
      throw std::runtime_error("cannot read scheduler process CPU time");
    return time.tv_sec * std::int64_t{1000000000} + time.tv_nsec;
  }
  static std::int64_t monotonic_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        Clock::now().time_since_epoch()).count();
  }
  StepCounterBatch start_step(const ScheduleBatch& batch) {
    StepCounterBatch stats;
    stats.forward_iter = ++forward_ct_;
    stats.launch_ts = std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
    stats.is_prefill = batch.forward_mode == ForwardMode::EXTEND ||
                       batch.forward_mode == ForwardMode::MIXED;
    stats.after_idle_gap = std::exchange(sched_idled_, false);
    stats.health_check = std::all_of(batch.reqs.begin(), batch.reqs.end(),
        [](const ReqPtr& req) { return req->rid.starts_with("HEALTH_CHECK"); });
    stats.batch_size = batch.reqs.size();
    for (const auto length : batch.extend_lens) stats.extend_num_tokens += length;
    return stats;
  }
  void finish_step(StepCounterBatch stats, std::int64_t batch_size, std::int64_t generated) {
    stats.batch_size = batch_size;
    step_counters_.record_step_counters(stats,
        std::chrono::duration<double>(Clock::now().time_since_epoch()).count(), generated);
    if (forward_pass_device_timer_) {
      forward_pass_device_timer_->report();
      metrics_reporter_.update_device_timer(
          std::chrono::duration<double>(Clock::now().time_since_epoch()).count(), kDecodeLogInterval);
    }
  }
  void start_scheduler_time_accounting() {
    if (enable_metrics_)
      metrics_reporter_.start_scheduler_time_accounting(monotonic_ns(), process_cpu_time_ns());
  }
  void record_scheduler_time(bool idle) {
    if (idle && scheduler_->running_batch().reqs.empty() &&
        scheduler_->waiting_queue().empty() && !scheduler_->chunked_req() &&
        !pending_extend_ && !pending_decode_ && !pending_speculative_) {
      sched_idled_ = true;
      if (forward_pass_device_timer_) {
        forward_pass_device_timer_->report();
        metrics_reporter_.reset_device_timer_window();
      }
    }
    if (!enable_metrics_) return;
    const auto now = monotonic_ns();
    metrics_reporter_.record_scheduler_time(idle, now, now,
        metrics_reporter_.needs_process_cpu_time(now) ? process_cpu_time_ns() : 0);
  }

  std::vector<scheduler_ipc::AbortReq> poll_timeout_aborts() const {
    std::vector<scheduler_ipc::AbortReq> aborts;
    for (TimeoutAbort &abort :
         scheduler_->poll_timeout_aborts(Req::Clock::now())) {
      aborts.push_back({std::move(abort.rid), false, std::move(abort.message)});
    }
    return aborts;
  }

  void invalidate_cuda_graphs() {
    if (!runtimes_.empty()) {
      throw std::logic_error(
          "CUDA graph invalidation requires an idle request runtime");
    }
    worker_->invalidate_decode_cuda_graphs();
  }

  // The largest used fraction of the token pools: full KV, sliding-window
  // KV and recurrent state.
  [[nodiscard]] double max_pool_usage() const {
    const auto usage = [](std::int64_t total, std::int64_t free) {
      return total > 0 ? static_cast<double>(total - free) / static_cast<double>(total) : 0.0;
    };
    const auto& config = cache_->config();
    return std::max({
        usage(config.kv_slots, cache_->available_kv() + cache_->evictable_kv()),
        usage(config.swa_kv_slots,
              std::max<std::int64_t>(cache_->available_swa(), 0) + cache_->evictable_swa()),
        usage(config.mamba_slots, cache_->available_mamba() + cache_->evictable_mamba())});
  }

  LoadSnapshot get_loads() const {
    LoadSnapshot load;
    step_counters_.update_load(load);
    load.max_total_num_tokens = cache_->config().kv_slots;
    load.max_running_requests = info_.max_running_requests;
    load.kv_available_tokens = cache_->available_kv();
    load.kv_evictable_tokens = cache_->evictable_kv();
    load.num_used_tokens = load.max_total_num_tokens - load.kv_available_tokens - load.kv_evictable_tokens;
    load.token_usage = load.max_total_num_tokens > 0
        ? static_cast<double>(load.num_used_tokens) / load.max_total_num_tokens : 0;
    load.mamba_available_tokens = cache_->available_mamba();
    load.mamba_evictable_tokens = cache_->evictable_mamba();
    load.mamba_used_tokens = cache_->config().mamba_slots - load.mamba_available_tokens - load.mamba_evictable_tokens;
    json::Value::Array graph_bs;
    for (const auto size : worker_->decode_cuda_graph_state().batch_sizes)
      graph_bs.emplace_back(size);
    load.decode_cuda_graph_bs = json::Value(std::move(graph_bs));
    if (info_.prefill_cuda_graph_bs) {
      json::Value::Array prefill_bs;
      for (const auto size : *info_.prefill_cuda_graph_bs)
        prefill_bs.emplace_back(size);
      load.prefill_cuda_graph_bs = json::Value(std::move(prefill_bs));
    }
    if (device_.is_cuda()) {
      cudaDeviceProp properties{};
      if (cudaGetDeviceProperties(&properties, device_.index()) == cudaSuccess)
        load.accelerator = properties.name;
    }
    const auto fraction = [](std::int64_t used, std::int64_t total) {
      return total > 0 ? static_cast<double>(used) / total : 0.;
    };
    const auto full_used = load.num_used_tokens;
    const auto full_usage = load.token_usage;
    const auto swa_capacity = cache_->config().swa_kv_slots;
    const auto swa_available = std::max<std::int64_t>(cache_->available_swa(), 0);
    const auto swa_evictable = cache_->evictable_swa();
    const auto swa_used = swa_capacity - swa_available - swa_evictable;
    const auto swa_usage = fraction(swa_used, swa_capacity);
    const auto mamba_usage = fraction(load.mamba_used_tokens, cache_->config().mamba_slots);
    load.num_used_tokens = std::max(full_used, swa_used);
    load.token_usage = std::max(full_usage, swa_usage);
    load.scheduler_metrics = json::Value(json::Value::Object{
        {"token_usage", json::Value(std::max(load.token_usage, mamba_usage))},
        {"full_token_usage", json::Value(full_usage)}, {"swa_token_usage", json::Value(swa_usage)},
        {"mamba_usage", json::Value(mamba_usage)}, {"kv_used_tokens", json::Value(full_used)},
        {"swa_available_tokens", json::Value(swa_available)}, {"swa_evictable_tokens", json::Value(swa_evictable)},
        {"swa_used_tokens", json::Value(swa_used)}, {"utilization", json::Value(0.)}});
    load.gen_throughput = std::chrono::duration<double>(Clock::now() - last_decode_stats_tic_).count() <= 30.
        ? load_gen_throughput_ : 0.;
    load.cache_hit_rate = metrics_reporter_.cache_hit_rate;
    load.scheduler_counters = metrics_reporter_.counters();
    load.scheduler_histograms = metrics_reporter_.histograms();
    auto stats = load.scheduler_metrics.object();
    std::int64_t decode_sum_seq_lens = 0;
    for (const auto& req : scheduler_->running_batch().reqs)
      decode_sum_seq_lens += req->sequence_length();
    stats.emplace("decode_sum_seq_lens", json::Value(decode_sum_seq_lens));
    stats.emplace("new_token_ratio", json::Value(scheduler_->new_token_ratio_tracker().current));
    stats.emplace("is_cuda_graph", json::Value(std::int64_t{metrics_reporter_.is_cuda_graph}));
    if (std::isfinite(metrics_reporter_.fwd_occupancy))
      stats.emplace("fwd_occupancy", json::Value(metrics_reporter_.fwd_occupancy));
    stats.emplace("page_size", json::Value(info_.kv_page_size));
    stats.emplace("context_len", json::Value(max_sequence_length_));
    stats.emplace("num_pages", json::Value(info_.kv_page_count));
    if (swa_capacity > 0) {
      stats.emplace("max_total_num_tokens_swa", json::Value(swa_capacity));
      // The window pool's numbers again, under its sub-pool name
      // (window_sub_pool_name): the per-window gauge families.
      const auto& window = cache_->config().sliding_window_size;
      const auto name = window ? "window_" + std::to_string(*window) : std::string("window");
      const auto by_window = [&](json::Value value) {
        return json::Value(json::Value::Object{{name, std::move(value)}});
      };
      stats.emplace("max_total_num_tokens_window", by_window(json::Value(swa_capacity)));
      stats.emplace("window_token_usage", by_window(json::Value(swa_usage)));
      stats.emplace("window_available_tokens", by_window(json::Value(swa_available)));
      stats.emplace("window_evictable_tokens", by_window(json::Value(swa_evictable)));
      stats.emplace("window_used_tokens", by_window(json::Value(swa_used)));
    }
    stats.emplace("spec_accept_length", json::Value(load_spec_accept_length_));
    stats.emplace("spec_accept_rate", json::Value(load_spec_accept_rate_));
    stats.emplace("spec_num_steps", json::Value(info_.speculative.num_steps));
    stats.emplace("spec_num_draft_tokens", json::Value(info_.speculative.num_draft_tokens));
    load.scheduler_metrics = json::Value(std::move(stats));
    if (info_.speculative_enabled() && spec_total_num_forward_ct_ > 0)
      load.speculative = json::Value(json::Value::Object{
          {"accept_length", json::Value(static_cast<double>(spec_total_num_accept_tokens_) / spec_total_num_forward_ct_)},
          {"accept_rate", json::Value(load_spec_accept_rate_)}});
    if (info_.memory_usage) update_memory_load(load, *info_.memory_usage);
    return SchedulerLoadInquirer{*scheduler_, std::move(load), grammar_manager_.size(),
        false, metrics_reporter_.recent_cache_hit_rate}.get_loads();
  }

  void shutdown_collectives() {
    // Best-effort local storage detach, before the rank's collectives close.
    if (cache_ && cache_->tree()) cache_->tree()->shutdown_storage_backend();
    worker_->shutdown_collectives();
  }
  bool supports_input_logprobs() const noexcept { return info_.supports_input_logprobs; }
  scheduler_ipc::PoolCapacities pool_capacities() const noexcept {
    return {static_cast<std::uint64_t>(info_.max_running_requests),
            info_.kv_page_size, info_.kv_page_count,
            info_.recurrent_state_capacity};
  }
  scheduler_ipc::RankResolvedArgs resolved_args() const {
    return {info_.mem_fraction_static, resolved_chunked_prefill_size_,
            info_.attention_backend, info_.moe_runner_backend,
            info_.kv_cache_dtype};
  }

  void note_dp_decode_graph(const ScheduleBatch& batch, EpochMetrics& metrics) const {
    if (!batch.global_num_tokens || batch.global_num_tokens->empty())
      throw std::logic_error("DP graph replay has no global token counts");
    const auto rows = *std::max_element(batch.global_num_tokens->begin(),
                                      batch.global_num_tokens->end());
    note_decode_graph(rows, metrics);
    metrics.concurrent_batch_cuda_graph_used = batch.batch_size() > 1;
  }

  // Ordinary and overlapped decode share ModelRunner's graph counters.
  void note_decode_graph(std::size_t rows, EpochMetrics &metrics) const {
    const DecodeGraphState state = worker_->decode_cuda_graph_state();
    const auto bucket = std::lower_bound(state.batch_sizes.begin(), state.batch_sizes.end(),
                                         static_cast<std::int64_t>(rows));
    if (bucket == state.batch_sizes.end() ||
        std::find(state.captured_graphs.begin(), state.captured_graphs.end(),
                  DecodeGraphKey{ForwardMode::DECODE, 1, *bucket}) == state.captured_graphs.end())
      return;
    metrics.cuda_graph_used_this_epoch = true;
    metrics.cuda_graph_nodes =
        worker_->decode_cuda_graph_node_count({ForwardMode::DECODE, 1, *bucket});
    metrics.cuda_graph_capture_count = state.capture_count;
    metrics.cuda_graph_replay_count = state.replay_count;
  }

  // speculative_num_draft_tokens - 1: the drafts one verify round proposes.
  std::int64_t spec_draft_tokens_per_round() const noexcept {
    return std::max<std::int64_t>(info_.speculative.num_draft_tokens - 1, 0);
  }

  // Every decode_log_interval (40) decode batches, TP rank 0 logs the batch
  // size, the pool usage, the speculative acceptance since the previous line,
  // whether the batch replayed a CUDA graph, the generation throughput since
  // the previous line and the queue.
  void log_decode_stats(const EpochResult &result) {
    if (enable_metrics_ && result.metrics.mode != ForwardMode::IDLE)
      metrics_reporter_.increment_cuda_graph_pass(
          result.metrics.mode != ForwardMode::DECODE, result.metrics.cuda_graph_used_this_epoch);
    if (result.metrics.mode != ForwardMode::DECODE)
      return;
    if (enable_metrics_)
      metrics_reporter_.increment_decode_tokens(result.metrics.timed_decode_tokens);
    decode_log_generated_tokens_ += result.metrics.timed_decode_tokens;
    if (++forward_ct_decode_ % kDecodeLogInterval != 0)
      return;
    const Clock::time_point now = Clock::now();
    const double gap = std::chrono::duration<double>(now - last_decode_stats_tic_).count();
    last_decode_stats_tic_ = now;
    const double throughput =
        gap > 0.0 ? static_cast<double>(decode_log_generated_tokens_) / gap : 0.0;
    load_gen_throughput_ = throughput;
    decode_log_generated_tokens_ = 0;
    const std::int64_t accept_tokens = spec_log_accept_tokens_;
    const std::int64_t correct_drafts = spec_log_correct_drafts_;
    const std::int64_t forward_ct = spec_log_forward_ct_;
    if (info_.speculative_enabled()) {
      spec_total_num_accept_tokens_ += accept_tokens;
      spec_total_num_forward_ct_ += forward_ct;
      load_spec_accept_length_ = forward_ct > 0 ? static_cast<double>(accept_tokens) / forward_ct : 0.;
      const auto proposed = forward_ct * spec_draft_tokens_per_round();
      load_spec_accept_rate_ = proposed > 0 ? static_cast<double>(correct_drafts) / proposed : 0.;
    }
    spec_log_accept_tokens_ = spec_log_correct_drafts_ = spec_log_forward_ct_ = 0;
    if (tp_rank_ != 0)
      return;
    // Decode usage message parts for a hybrid SSM pool.
    const std::int64_t full_capacity = cache_->config().kv_slots;
    const std::int64_t full_used =
        full_capacity - (cache_->available_kv() + cache_->evictable_kv());
    const std::int64_t mamba_capacity = cache_->config().mamba_slots;
    const std::int64_t mamba_used =
        mamba_capacity - (cache_->available_mamba() + cache_->evictable_mamba());
    std::ostringstream message;
    message << std::fixed << std::setprecision(2) << "Decode batch, #running-req: "
            << result.metrics.request_count << ", #full token: " << full_used
            << ", full token usage: "
            << (full_capacity > 0 ? static_cast<double>(full_used) / full_capacity : 0.0)
            << ", mamba num: " << mamba_used << ", mamba usage: "
            << (mamba_capacity > 0 ? static_cast<double>(mamba_used) / mamba_capacity : 0.0)
            << ", ";
    if (info_.speculative_enabled()) {
      const std::int64_t proposed = forward_ct * spec_draft_tokens_per_round();
      message << "accept len: "
              << (forward_ct > 0 ? static_cast<double>(accept_tokens) / forward_ct : 0.0)
              << ", accept rate: "
              << (proposed > 0 ? static_cast<double>(correct_drafts) / proposed : 0.0) << ", ";
    }
    message << "cuda graph: " << (result.metrics.cuda_graph_used_this_epoch ? "True" : "False")
            << ", gen throughput (token/s): " << throughput
            << ", #queue-req: " << scheduler_->waiting_queue().size();
    std::cerr << message.str() << std::endl;
  }

  // Cache flush: a fully idle scheduler (no request, no launched step) resets
  // the prefix cache, the request pool and the KV and recurrent allocators; the
  // device allocator keeps its cached blocks. The last batch's results are
  // processed first: an idle loop has drained its result queue.
  std::optional<ExternalCorpusReqOutput> handle_external_corpus(ExternalCorpusReqInput req) {
    if (!external_corpus_manager_)
      return external_corpus_error(req, "Ngram speculative decoding is not enabled.");
    return std::visit([&](auto& value) -> std::optional<ExternalCorpusReqOutput> {
      using T = std::decay_t<decltype(value)>;
      if constexpr (std::is_same_v<T, AddExternalCorpusReqInput>) {
        if (auto result = external_corpus_manager_->add(std::move(value))) return ExternalCorpusReqOutput{std::move(*result)};
        return std::nullopt;
      } else if constexpr (std::is_same_v<T, RemoveExternalCorpusReqInput>) {
        return ExternalCorpusReqOutput{external_corpus_manager_->remove(value)};
      } else return ExternalCorpusReqOutput{external_corpus_manager_->list(value)};
    }, req.request);
  }
  std::vector<ExternalCorpusReqOutput> check_pending_corpus_load() {
    if (external_corpus_manager_) external_corpus_manager_->check_pending_load();
    auto result = std::move(corpus_replies_);
    corpus_replies_.clear();
    return result;
  }
  bool has_pending_corpus_load() const noexcept {
    return external_corpus_manager_ && external_corpus_manager_->has_pending_load();
  }
  // Attach, detach and clear of HiCache storage. Idleness is the request view
  // (no running or queued request), identical on every rank; in-flight L2/L3
  // transfers are the attachment's to settle.
  HiCacheStorageReqOutput handle_hicache_storage(const HiCacheStorageReqInput& req) {
    HiCacheStorageReqOutput out{req.request_id, false, ""};
    auto* tree = cache_->tree();
    if (!hicache_.enable_hierarchical_cache || !tree) {
      out.message = "Hierarchical cache is not enabled.";
      return out;
    }
    const bool idle = runtimes_.empty() && !pending_speculative_ && !pending_decode_ &&
                      !pending_extend_ && scheduler_->waiting_queue().empty();
    const auto not_idle = [&](const char* action) {
      return std::string("Reject ") + action + ": scheduler is not idle. #queue-req=" +
             std::to_string(scheduler_->waiting_queue().size()) +
             " #running-req=" + std::to_string(scheduler_->running_batch().reqs.size());
    };
    if (const auto* attach = std::get_if<AttachHiCacheStorageReqInput>(&req.request)) {
      if (!idle) {
        out.message = not_idle("attach");
        return out;
      }
      const auto& served = hicache_storage_.served_model_name;
      std::tie(out.success, out.message) = tree->attach_storage_backend(
          attach->hicache_storage_backend, attach->hicache_storage_backend_extra_config_json,
          served.empty() ? std::nullopt : std::optional<std::string>(served),
          attach->hicache_storage_prefetch_policy, attach->hicache_write_policy);
      if (out.success)
        std::cerr << "Attached HiCache storage backend: " << attach->hicache_storage_backend << '\n';
    } else if (std::holds_alternative<DetachHiCacheStorageReqInput>(req.request)) {
      if (!idle) {
        out.message = not_idle("detach");
        return out;
      }
      const bool was_enabled = tree->enable_storage();
      auto [ok, message] = tree->detach_storage_backend();
      // "Already disabled / nothing to do" is success, for idempotence.
      if (ok || !was_enabled) {
        out.success = true;
        out.message = message.empty() ? "HiCache storage backend is detached." : message;
        std::cerr << "Detached HiCache storage backend.\n";
      } else {
        out.message = std::move(message);
      }
    } else {
      // Clearing reports success once HiCache is on.
      (void)tree->clear_storage_backend();
      out.success = true;
    }
    hicache_storage_backend_type_ = tree->storage_backend_type();
    return out;
  }
  bool flush_cache() {
    if (!is_fully_idle()) {
      std::cerr << "Cache not flushed because there are pending requests. #queue-req: "
                << scheduler_->waiting_queue().size()
                << ", #running-req: " << scheduler_->running_batch().reqs.size() << std::endl;
      return false;
    }
    apply_deferred();
    process_pending_results();
    if (!cache_->reset())
      return false;
    request_pool_.clear();
    grammar_manager_.clear();
    // Reset the decode/speculative windows, leaving cumulative Prometheus
    // observations intact.
    forward_ct_decode_ = decode_log_generated_tokens_ = 0;
    spec_log_accept_tokens_ = spec_log_correct_drafts_ = spec_log_forward_ct_ = 0;
    spec_total_num_accept_tokens_ = spec_total_num_forward_ct_ = 0;
    load_spec_accept_length_ = load_spec_accept_rate_ = 0.;
    worker_->clear_cache_pool();
    // The allocator's unused blocks stay cached rather than going back to the
    // driver: they stay within the memory the server already sized for, and
    // returning them would make the next prefill pay cudaMalloc again (+10 to
    // +40 ms on V4.1 TP8).
    if (device_.is_cuda()) {
      memory_trace_phase(device_.index(), "flush");
      memory_trace_blocks(device_.index(), "flush");
    }
    std::cerr << "Cache flushed successfully!" << std::endl;
    return true;
  }
};

SchedulerLoop::SchedulerLoop(std::unique_ptr<TpModelWorker> worker,
                             SchedulerLoopConfig config)
    : impl_(std::make_unique<Impl>(std::move(worker), std::move(config))) {}

SchedulerLoop::~SchedulerLoop() = default;
std::optional<ExternalCorpusReqOutput> SchedulerLoop::handle_external_corpus(ExternalCorpusReqInput req) {
  return impl_->handle_external_corpus(std::move(req));
}
std::vector<ExternalCorpusReqOutput> SchedulerLoop::check_pending_corpus_load() {
  return impl_->check_pending_corpus_load();
}
bool SchedulerLoop::has_pending_corpus_load() const noexcept { return impl_->has_pending_corpus_load(); }
HiCacheStorageReqOutput SchedulerLoop::handle_hicache_storage(const HiCacheStorageReqInput& req) {
  return impl_->handle_hicache_storage(req);
}

void SchedulerLoop::set_grammar_sync(std::function<void(std::vector<std::uint8_t>&)> sync) {
  impl_->grammar_manager_.set_sync(std::move(sync));
}

void SchedulerLoop::set_custom_cpu_groups(std::shared_ptr<CustomCpuGroupFactory> groups) {
  if (impl_->hicache_initialized_)
    throw std::logic_error("custom CPU groups must be set before HiCache attaches");
  impl_->custom_cpu_groups_ = std::move(groups);
}

void SchedulerLoop::set_cpu_group(std::shared_ptr<CpuGroup> group,
                                  std::shared_ptr<CpuGroup> world) {
  if (!group || !world) throw std::invalid_argument("scheduler CPU group cannot be null");
  // The cache group is the whole launch group, or one attention shard of it.
  if (impl_->hicache_.enable_hierarchical_cache &&
      (impl_->hicache_initialized_ || world->world_size() != impl_->hicache_world_size_ ||
       world->rank() != impl_->tp_rank_ || world->world_size() % group->world_size() != 0 ||
       group->rank() != world->rank() % group->world_size()))
    throw std::logic_error("HiCache startup requires its original unbound launch group");
  if (auto* tree = impl_->cache_->tree()) {
    UnifiedRadixCache::HiCacheEventSync sync;
    sync.tp_world_size = group->world_size();
    sync.all_reduce = [group](std::span<std::int64_t> values) {
      group->all_reduce_min(values);
    };
    tree->set_hicache_event_sync(std::move(sync));
  }
  if (!impl_->hicache_.enable_hierarchical_cache) return;
  // The current launcher is single-node: its world is also ranks_per_host,
  // and auto-sizing reduces over the world, attention shards included.
  // Bind before rank readiness so no request can observe a partial stack.
  HostStackParams params;
  params.construction.sample = make_host_memory_sampler(world->world_size(), {});
  const HostAllocationOptions host_allocation;
  params.construction.allocate = make_mmap_host_allocator(host_allocation);
  params.construction.pin_memory = host_allocation.pin_memory;
  auto storage = impl_->hicache_storage_;
  // Storage config: attention-TP rank/size under DP attention, so shards share
  // page files and each shard's attention rank 0 writes.
  storage.tp_rank = group->rank();
  storage.tp_size = group->world_size();
  // The storage workers' dedicated groups.
  if (group->world_size() > 1 && impl_->custom_cpu_groups_)
    storage.make_sync_group = [groups = impl_->custom_cpu_groups_]() -> StorageAllReduceMin {
      return [group = groups->create()](std::span<std::int64_t> values) {
        group->all_reduce_min(values);
      };
    };
  attach_hicache(*impl_->cache_, impl_->hicache_, std::move(params),
      impl_->worker_->get_hicache_device_pools(), [world](double ratio) {
        world->all_reduce_min(std::span<double>(&ratio, 1));
        return ratio;
      }, storage);
  impl_->worker_->register_hicache_layer_transfer_counter(
      impl_->cache_->tree()->layer_done_counter());
  impl_->hicache_storage_backend_type_ = impl_->cache_->tree()->storage_backend_type();
  impl_->hicache_initialized_ = true;
}

bool SchedulerLoop::submit(
    const scheduler_ipc::TokenizedGenerateReqInput &request) {
  return impl_->submit(request);
}

RankExecution::StepResult
SchedulerLoop::abort(const scheduler_ipc::AbortReq &request) {
  EpochResult aborted = impl_->abort(request);
  if (aborted.token_output) {
    aborted.token_output->runtime_metrics =
        make_runtime_metrics(aborted, impl_->cumulative_metrics_, false);
  }
  return {aborted.epoch, std::move(aborted.result_digest),
          std::move(aborted.token_output)};
}

RankExecution::StepResult
SchedulerLoop::execute_epoch(const scheduler_ipc::SchedulerStep &step,
                             PlanReady plan_ready) {
  EpochResult result = impl_->execute_epoch(step, plan_ready);
  if (result.metrics.mode == ForwardMode::IDLE)
    impl_->record_scheduler_time(true);
  impl_->log_decode_stats(result);
  scheduler_ipc::RuntimeMetrics metrics =
      make_runtime_metrics(result, impl_->cumulative_metrics_);
  if (result.token_output)
    result.token_output->runtime_metrics = std::move(metrics);
  return {result.epoch, std::move(result.result_digest),
          std::move(result.token_output), result.should_exit};
}

void SchedulerLoop::set_ingress_activity(std::shared_ptr<IngressActivity> activity) {
  impl_->ingress_activity_ = std::move(activity);
}

void SchedulerLoop::set_dp_attention(const ParallelTopology& topology,
                                    MLPSyncBatchInfo::Exchange exchange) {
  impl_->set_dp_attention(topology, std::move(exchange));
}

LoadSnapshot SchedulerLoop::get_loads() const { return impl_->get_loads(); }
void SchedulerLoop::start_scheduler_time_accounting() { impl_->start_scheduler_time_accounting(); }
void SchedulerLoop::record_scheduler_active() { impl_->record_scheduler_time(false); }
void SchedulerLoop::record_scheduler_idle() { impl_->record_scheduler_time(true); }

ResourceObservation SchedulerLoop::observe_resources() const {
  return impl_->observe_resources();
}

scheduler_ipc::PoolCapacities
SchedulerLoop::pool_capacities() const noexcept {
  return impl_->pool_capacities();
}

scheduler_ipc::RankResolvedArgs SchedulerLoop::resolved_args() const {
  return impl_->resolved_args();
}

std::size_t SchedulerLoop::active_request_count() const noexcept {
  return impl_->active_request_count();
}

bool SchedulerLoop::is_fully_idle() const { return impl_->is_fully_idle(); }

std::vector<scheduler_ipc::AbortReq> SchedulerLoop::poll_timeout_aborts() const {
  return impl_->poll_timeout_aborts();
}

void SchedulerLoop::invalidate_cuda_graphs() { impl_->invalidate_cuda_graphs(); }

void SchedulerLoop::shutdown_collectives() { impl_->shutdown_collectives(); }

bool SchedulerLoop::supports_input_logprobs() const noexcept {
  return impl_->supports_input_logprobs();
}

bool SchedulerLoop::flush_cache() { return impl_->flush_cache(); }

} // namespace qvac_grid
