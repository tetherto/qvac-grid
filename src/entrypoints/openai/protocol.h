#pragma once

#include "qvac_grid/entrypoints/http_request.h"

// Private contracts shared by the HTTP transport and OpenAI serving modules.
// Request conversion, generation lifecycle and serializers use these same types.

#include "qvac_grid/model_executor/generation_runtime.h"
#include "qvac_grid/entrypoints/v1_loads.h"
#include "qvac_grid/entrypoints/openai/serving_tokenize.h"
#include "qvac_grid/entrypoints/serving_engine.h"
#include "qvac_grid/managers/scheduler_launcher.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/entrypoints/http_intake.h"
#include "qvac_grid/entrypoints/http_socket.h"
#include "qvac_grid/entrypoints/http_event_signal.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/entrypoints/server_args.h"
#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/entrypoints/openai/serving_chat.h"
#include "qvac_grid/function_call/json_schema_constraint.h"
#include "qvac_grid/model_executor/serving_model_adapter.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <fcntl.h>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <netinet/in.h>
#include <poll.h>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace qvac_grid::http {


using namespace qvac_grid::http_json;

struct HttpMetrics {
  std::atomic<std::uint64_t> requests{0};
  std::atomic<std::uint64_t> generation_requests{0};
  std::atomic<std::uint64_t> completed_requests{0};
  std::atomic<std::uint64_t> failed_requests{0};
  std::atomic<std::uint64_t> rejected_requests{0};
  std::atomic<std::uint64_t> prompt_tokens{0};
  std::atomic<std::uint64_t> completion_tokens{0};
  // Lifetime speculative decode metrics, matching Scheduler's
  // spec_total_num_accept_tokens / spec_total_num_forward_ct.  A verify
  // forward always emits its target token plus each accepted draft token.
  std::atomic<std::uint64_t> spec_accept_tokens{0};
  std::atomic<std::uint64_t> spec_forward_count{0};
  std::atomic<std::uint64_t> active_requests{0};
};

struct Response {
  int status;
  std::string reason, body;
  std::string content_type = "application/json";
};
using qvac_grid::ServerArgs;
using qvac_grid::parse_server_args;
using qvac_grid::make_runtime_context;
enum class EndpointKind { Generate, Completion, ChatCompletion, Responses };
// serving_responses: what a /v1/responses request keeps for its response
// (the request fields the response echoes, already serialized) and for
// turning the chat output into Responses output items.
struct ResponsesRequestState {
  std::string response_id;  // request_id, else "resp_" + uuid4 hex
  std::string model;        // request.model
  std::string tools_json = "[]";
  std::string tool_choice_json = "\"auto\"";
  bool parallel_tool_calls = true;
  std::string instructions_json = "null";
  std::string max_output_tokens_json = "null";
  std::string reasoning_json = "{\"effort\":null,\"summary\":null}";
  std::string store_json = "true";
  std::string temperature_json = "null";
  // request.text.model_dump(by_alias=True, exclude_none=True); empty when the
  // request has no `text`, so the echo depends on the output.
  std::string text_json;
  std::string top_p_json = "null";
  std::string truncation_json = "\"disabled\"";
  std::string user_json = "null";
  std::string metadata_json = "{}";
  std::optional<std::int64_t> max_output_tokens;
  bool explicit_temperature = false;
  // Output: custom tool names (shimmed as function tools), the include
  // flags, reasoning.summary, whether calls may follow a message (the
  // stream's phase buffering) and whether required/named tool output is the
  // generic JSON array (no tool-call parser).
  std::vector<std::string> custom_tool_names;
  bool include_output_logprobs = false;
  bool include_encrypted_reasoning = false;
  bool wants_summary = false;
  bool can_call_tools = false;
  bool parse_required_json = false;
};
// A /v1/responses rejection with the Responses error envelope:
// {"error": {"message", "type", "param", "code"}}.
class ResponsesHttpError final : public std::invalid_argument {
public:
  ResponsesHttpError(int status, std::string message,
                     std::string type = "invalid_request_error",
                     std::optional<std::string> param = std::nullopt)
      : std::invalid_argument(std::move(message)), status_(status),
        type_(std::move(type)), param_(std::move(param)) {}
  [[nodiscard]] int status() const noexcept { return status_; }
  [[nodiscard]] const std::string &type() const noexcept { return type_; }
  [[nodiscard]] const std::optional<std::string> &param() const noexcept { return param_; }

private:
  int status_;
  std::string type_;
  std::optional<std::string> param_;
};
struct GenerationRequest {
  std::string request_id;
  std::vector<std::uint32_t> prompt_token_ids;
  std::vector<qvac_grid::ImageData> image_data;
  std::optional<qvac_grid::MultimodalProcessorOutput> mm_inputs;
  // The request value when given, otherwise the endpoint default (completions
  // 16, /generate 128) or, for chat, the scheduler's context-derived bound.
  std::uint32_t max_new_tokens = 0;
  std::optional<std::uint32_t> requested_max_new_tokens;
  qvac_grid::SamplingParameters sampling;
  std::int64_t priority = 0;
  // The request's routed_dp_rank (deprecated alias data_parallel_rank).
  std::optional<std::int64_t> routed_dp_rank;
  bool cacheable = true, stream = false;
  bool stream_include_usage = false;
  bool stream_continuous_usage = false;
  std::uint32_t candidate_count = 1;
  // A /generate batch (a list of texts or token lists): one parsed request
  // per item, in order. Empty for a single prompt.
  std::vector<GenerationRequest> batch_items;
  bool return_logprobs = false;
  std::uint32_t top_logprobs = 0;
  // /generate only: return_text_in_logprobs and logprob_start_len.
  bool return_text_in_logprobs = false;
  std::int64_t logprob_start_len = -1;
  bool echo = false;
  bool skip_special_tokens = true;
  bool no_stop_trim = false;
  EndpointKind endpoint = EndpointKind::Generate;
  std::vector<qvac_grid::FunctionTool> tools;
  // Prompt thinking mode handed to the chat encoder (diagnostics only).
  bool prompt_thinking = false;
  // Reasoning parser knobs (serving_chat ReasoningParser construction).
  bool force_reasoning = false;
  bool separate_reasoning = true;
  bool stream_reasoning = true;
  bool force_nonempty_content = false;
  bool parallel_tool_calls = true;
  // The reasoning and tool-call parsers serving this request (empty names
  // when a parser is not configured).
  qvac_grid::ChatParsers parsers;
  // Chat completions: the rendered prompt before tokenization, the
  // continue_final_message prefix appended after it, and the reasoning effort
  // handed to the chat encoder ("" means none).
  std::string prompt_text;
  std::string assistant_prefix;
  std::string reasoning_effort;
  using ToolChoice = qvac_grid::ToolChoice;
  ToolChoice tool_choice = ToolChoice::Auto;
  std::string named_tool;
  // FullAssistantGrammar: the tool-call format's EBNF grammar over the whole
  // assistant turn, applied without the reasoning constraint wrapper.
  enum class ConstraintKind { None, JsonSchema, Regex, Grammar, FullAssistantGrammar };
  ConstraintKind constraint_kind = ConstraintKind::None;
  std::string constraint;
  // meta_info inputs: the receipt time behind e2e_latency and the think-end
  // token ids the scheduler counts reasoning_tokens against; empty when the
  // request does not require reasoning.
  std::chrono::steady_clock::time_point received =
      std::chrono::steady_clock::now();
  std::vector<std::uint32_t> think_end_ids;
  // The chat encoding adapter's token-id output parser; empty keeps the text
  // parsers.
  qvac_grid::ChatTokenOutputParserFactory output_parser;
  // /v1/responses only (the request is otherwise served as a chat request).
  std::shared_ptr<const ResponsesRequestState> responses;
};

// What the model's runtime and the server options allow a request to use.
struct RequestCapabilities {
  bool input_logprobs = false;       // logprob_start_len >= 0
  bool prefill_only = false;         // max_new_tokens == 0 on /generate
  bool model_sampling_defaults = true;  // --sampling-defaults model
  // The reasoning and tool-call parsers, by name. Without a tool parser,
  // required/named choices use the generic JSON array constraint; output
  // remains raw content. nullopt takes the serving adapter's defaults.
  std::optional<qvac_grid::ChatParsers> parsers;
  bool tokenize_only = false;
  std::uint32_t num_reserved_tokens = 0;
  qvac_grid::MultimodalProcessor* mm_processor = nullptr;
  bool image_speculation = false;
  qvac_grid::ImageSpeculativeMode image_speculative_mode = qvac_grid::ImageSpeculativeMode::Unsupported;
  // Resolved checkpoint capability, independent of processor availability.
  std::optional<bool> is_multimodal;
  std::int64_t max_batch_reqs_per_http_req = 4096;
  // The number of DP ranks, dp_size * attn_dp_size: the routed_dp_rank
  // range.
  std::int64_t num_dp_ranks = 1;
  // The served model name /v1/responses validates `model` against.
  std::string served_model_name;
};

// The finish_reason dict carried in meta_info: a matched stop token, a
// matched stop string, the length limit or an abort. The OpenAI layers reduce
// it to finish_reason (its type) and matched_stop (its `matched` value, only
// present for the stop variants).
struct FinishInfo {
  enum class Type { Stop, Length, Abort };
  Type type = Type::Stop;
  std::optional<std::uint32_t> matched_token_id;
  std::optional<std::string> matched_string;
  std::size_t length = 0;
  std::string message;
  std::optional<int> status_code;
  std::optional<std::string> err_type;
};
class GenerationHttpError final : public std::runtime_error {
public:
  GenerationHttpError(int status, std::string message,
                      bool response_already_written = false)
      : std::runtime_error(std::move(message)), status_(status),
        response_already_written_(response_already_written) {}

  [[nodiscard]] int status() const noexcept { return status_; }
  [[nodiscard]] bool response_already_written() const noexcept {
    return response_already_written_;
  }

private:
  int status_;
  bool response_already_written_;
};

struct StopMatch {
  std::size_t position = 0;
  std::size_t length = 0;
};

// A stop string that ends a choice: where its visible text ends and the
// string. A runtime that evaluates stop strings reports the match in its
// finish reason (FINISH_MATCHED_STR), and the text is cut at its first
// occurrence, or kept whole when the decoded text does not contain it.
// Otherwise this server finds the first stop string in the text and the
// caller cancels the request.
struct TextStop {
  std::size_t visible_end = 0;
  std::string matched;
};

class RequestEventChannel final {
public:
  explicit RequestEventChannel(std::shared_ptr<qvac_grid::HttpEventSignal> signal = {})
      : signal_(std::move(signal)) {}
  void push(qvac_grid::GenerationEvent event) {
    {
      std::lock_guard lock(mutex_);
      constexpr std::size_t kMaximumQueuedEvents = 8;
      if (events_.size() >= kMaximumQueuedEvents) {
        if (!event.finish_reason) {
          auto replace = std::find_if(
              events_.rbegin(), events_.rend(),
              [](const auto &queued) { return !queued.finish_reason; });
          if (replace != events_.rend()) {
            *replace = std::move(event);
            notify();
            return;
          }
        } else {
          events_.erase(
              std::remove_if(
                  events_.begin(), events_.end(),
                  [](const auto &queued) { return !queued.finish_reason; }),
              events_.end());
        }
      }
      events_.push_back(std::move(event));
    }
    notify();
  }
  std::optional<qvac_grid::GenerationEvent> wait(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    condition_.wait_for(lock, timeout, [&] { return !events_.empty(); });
    if (events_.empty())
      return std::nullopt;
    auto event = std::move(events_.front());
    events_.pop_front();
    return event;
  }

private:
  void notify() {
    condition_.notify_one();
    if (signal_) signal_->notify();
  }
  std::shared_ptr<qvac_grid::HttpEventSignal> signal_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::deque<qvac_grid::GenerationEvent> events_;
};
class RuntimeEventRouter final {
public:
  explicit RuntimeEventRouter(qvac_grid::GenerationRuntime &runtime)
      : runtime_(runtime), dispatcher_([this] { dispatch(); }) {}
  ~RuntimeEventRouter() {
    stopping_ = true;
    dispatcher_.join();
  }
  std::shared_ptr<RequestEventChannel> register_request(
      const std::string &id,
      std::shared_ptr<qvac_grid::HttpEventSignal> signal = {}) {
    auto channel = std::make_shared<RequestEventChannel>(std::move(signal));
    std::lock_guard lock(mutex_);
    if (!channels_.emplace(id, channel).second)
      throw std::runtime_error("duplicate HTTP request ID");
    return channel;
  }
  void unregister_request(std::string_view id) {
    std::lock_guard lock(mutex_);
    channels_.erase(std::string(id));
  }

private:
  void dispatch() {
    while (!stopping_.load()) {
      auto event = runtime_.wait_event(std::chrono::milliseconds(100));
      if (!event)
        continue;
      std::shared_ptr<RequestEventChannel> channel;
      {
        std::lock_guard lock(mutex_);
        const auto it = channels_.find(event->request_id);
        if (it != channels_.end())
          channel = it->second;
      }
      if (channel)
        channel->push(std::move(*event));
    }
  }
  qvac_grid::GenerationRuntime &runtime_;
  std::atomic<bool> stopping_{false};
  std::mutex mutex_;
  std::unordered_map<std::string, std::shared_ptr<RequestEventChannel>>
      channels_;
  std::thread dispatcher_;
};

// One finished candidate after detokenizer_manager's stop trimming, with
// the meta_info counters the OpenAI layers read.
struct ChoiceOutput {
  qvac_grid::GenerationResult result;
  std::vector<std::uint32_t> visible_output_ids;
  FinishInfo finish;
  std::size_t completion_tokens = 0;
  std::size_t reasoning_tokens = 0;
  std::size_t cached_tokens = 0;
  double e2e_latency = 0.0;
};

// The meta_info of a request's output: id, finish_reason, prompt_tokens,
// weight_version, num_retractions, the logprob members,
// reasoning/completion/cached token counts, then e2e_latency (finished only)
// and response_sent_to_client_ts (the first chunk sent). weight_version is
// ServerArgs' default; retractions are cumulative across request replay.
struct MetaInfo {
  std::string id;
  std::optional<FinishInfo> finish;
  std::size_t prompt_tokens = 0;
  std::size_t completion_tokens = 0;
  std::size_t cached_tokens = 0;
  std::size_t reasoning_tokens = 0;
  std::string logprob_members;
  std::optional<double> e2e_latency;
  // Speculative-decoding metrics (finished requests of a speculative
  // server), already serialized.
  std::string spec_members;
  std::optional<std::int64_t> dp_rank;
  std::optional<double> response_sent_to_client_ts;
  std::uint64_t retraction_count = 0;
  std::uint64_t cached_tokens_device = 0;
  std::uint64_t cached_tokens_host = 0;
  // Cached-token details: the L3 tier and the attached storage backend's class
  // name (empty: no storage backend).
  std::uint64_t cached_tokens_storage = 0;
  std::string storage_backend;
};

// A chat stream chunk: the role, content, reasoning, standalone-logprobs and
// finish chunks. The delta omits unset role/content but always carries
// reasoning_content; StreamChoice always carries
// logprobs/finish_reason/matched_stop; usage is omitted when unset.
struct ChatSseChunk {
  std::size_t index = 0;
  std::optional<std::string> role;
  std::optional<std::string> content;
  std::optional<std::string> reasoning_content;
  std::string logprobs;
  std::optional<std::string> finish_reason;
  std::string matched_stop = "null";
  std::string usage;
};

// serving_chat._generate_stream_content for one tokenizer_manager output:
// the reasoning chunk first, then either the tool-parser path (pydantic
// content chunk, tool-call chunks) or the plain content chunk, with the
// step's logprobs attached to the first chunk emitted and flushed standalone
// when nothing carried them. `flush` runs the parsers' stream-end handling
// (skipped for aborts).
// A streamed choice's output parsing: the text reasoning and tool-call
// parsers, or the chat encoding adapter's token-id parser, which consumes the
// new output ids of each engine chunk.
struct ChatStreamOutput {
  std::string usage;
  std::unique_ptr<qvac_grid::ServingOutputStreamParser> text;
  std::unique_ptr<qvac_grid::ChatTokenOutputParser> tokens;
  std::size_t consumed_tokens = 0;
  bool token_tool_calls = false;
  [[nodiscard]] bool has_tool_calls() const {
    return tokens ? token_tool_calls : text->has_tool_calls();
  }
};

extern volatile std::sig_atomic_t shutdown_requested;
extern "C" void request_shutdown(int);
extern int fatal_signal_pipe[2];
extern "C" void request_fatal_exit(int);
// The value of a query parameter (the last one given), unparsed.
std::optional<std::string> query_parameter(std::string_view query, std::string_view name);
extern thread_local std::string response_headers;
extern thread_local std::string response_request_id;
extern thread_local bool sse_started;
extern thread_local bool sse_finished;
extern thread_local bool response_write_failed;
void send_all(int socket, std::string_view data);
extern thread_local qvac_grid::IntakeTurn *intake_turn;
void intake_wait();
void intake_release();
std::string ids_json(const std::vector<std::uint32_t> &ids);
std::string number_json(double value);
// A token's bytes as a JSON array: the supported byte-level BPE tokenizer
// already returns original bytes; only the token display string is lossy.
std::string bytes_json(std::string_view raw);
std::string schema_type(const qvac_grid::json::Value &schema);
void collect_schema_properties(
    const qvac_grid::json::Value &schema,
    std::map<std::string, std::string, std::less<>> &properties);
std::vector<qvac_grid::FunctionTool>
parse_function_tools(const qvac_grid::json::Value &value,
                     std::string_view raw_request);
std::vector<qvac_grid::ChatToolCall>
parse_message_tool_calls(const qvac_grid::json::Value &value);
std::uint32_t json_count(const qvac_grid::json::Value &value,
                         std::string_view label);
std::uint32_t parse_openai_n(const json::Value& value);
std::uint32_t parse_sample_n(const json::Value& value, std::int64_t maximum);
std::uint32_t parse_top_logprobs(const json::Value& value, std::string_view field,
                                 std::int64_t vocab_size);
std::optional<std::uint32_t> chat_output_limit(const json::Value::Object& root);
std::int64_t parse_logprob_start_len(const json::Value& value, bool return_logprobs);
std::vector<std::uint32_t> parse_token_ids(const qvac_grid::json::Value &value,
                                           std::string_view label);
// Sampling parameter validation and normalization, including each field's
// accepted JSON shapes. `vocab_size` is model config vocab_size (0 = unknown).
void parse_sampling(const qvac_grid::json::Value::Object &values,
                    GenerationRequest &request, std::int64_t vocab_size);
void validate_request_features(const qvac_grid::json::Value::Object &values,
                               bool generate, std::int64_t vocab_size);
std::string parse_chat_content(const qvac_grid::json::Value &content, bool system,
                               bool &has_image, std::string_view image_placeholder="<|vision_start|><|image_pad|><|vision_end|>",
                               std::string_view video_placeholder="");
std::vector<qvac_grid::ChatMessage> parse_chat_messages(const qvac_grid::json::Value &value,
                                                  bool &has_image, bool tokenize_only = false,
                                                  std::string_view image_placeholder="<|vision_start|><|image_pad|><|vision_end|>",
                               std::string_view video_placeholder="");
// SGLANG_TOOL_STRICT_LEVEL (0 off, 1 function, 2 parameter; unset is 0),
// read per request.
int tool_strict_level();
// Serializes a parsed JSON value (integers retain all 64 bits).
std::string json_text(const qvac_grid::json::Value &value);
// `context_length` is the server's --context-length; `vocab_size` is
// config.json vocab_size.
GenerationRequest
parse_generation_request(const Request &request,
                         qvac_grid::NativeTokenizerManager &tokenizer,
                         const qvac_grid::ServingModelAdapter &serving_adapter,
                         std::string request_id,
                         std::uint32_t context_length,
                         std::int64_t vocab_size,
                         RequestCapabilities capabilities = {});
// uuid.uuid4().hex: 32 lowercase hex digits carrying the RFC 4122 version 4
// / variant 1 bits. It is the rid that every response echoes as its id.
std::string uuid4_hex();
// The tool call id for every parser except kimi_k2/k3:
// f"call_{uuid.uuid4().hex[:24]}".
std::string new_tool_call_id();
// int(time.time()) behind every `created` field.
std::int64_t unix_seconds();
// The wall-clock value behind meta_info.response_sent_to_client_ts.
double unix_seconds_realtime();
std::string quoted_json(std::string_view text);
std::string optional_string_json(const std::optional<std::string> &text);
std::string_view finish_type_name(FinishInfo::Type type);
std::string matched_stop_json(const FinishInfo &finish);
std::string finish_reason_json(const FinishInfo &finish);
extern bool enable_cache_report;
// The usage object: with --enable-cache-report, publish radix-prefix reuse
// through OpenAI's cached_tokens field, including zero on a miss. With
// reporting disabled, chat/non-stream responses use None and completion usage
// chunks omit it.
std::string usage_json(std::size_t prompt_tokens, std::size_t completion_tokens,
                       std::size_t cached_tokens,
                       std::size_t reasoning_tokens, bool exclude_none);
std::string continuous_usage_json(std::size_t prompt_tokens, std::size_t completion_tokens,
                                  std::optional<std::size_t> cached_tokens, std::size_t reasoning_tokens);
// Output tokens up to and including the first think_end_ids match, or every
// output token when it never appears. Only require_reasoning requests count
// (think_end_ids is empty otherwise).
std::size_t
reasoning_token_count(const std::vector<std::uint32_t> &output_ids,
                      const std::vector<std::uint32_t> &think_end_ids);
// protocol.ToolCall: index is the call ordinal, matching streaming deltas.
std::string tool_calls_json(const qvac_grid::ParsedAssistantOutput &parsed);
// The chat choice's logprobs object (ChoiceLogprobs).
std::string chat_logprobs_json(
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer);
// Completion logprobs in OpenAI style: text offsets are not supported and
// always -1.
std::string completion_logprobs_json(
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer);
qvac_grid::ReasoningParseOptions reasoning_parse_options(
    const GenerationRequest &request);
// Stop trimming for the token case: a Stop finish with a matched token id
// drops that (last) token unless no_stop_trim.
std::vector<std::uint32_t>
visible_output_token_ids(const std::vector<std::uint32_t> &token_ids,
                         const std::optional<qvac_grid::GenerationFinishReason> &finish,
                         bool no_stop_trim);
// A speculative decode event can contain several accepted tokens ending in
// EOS, while the terminal event that carries FinishReason arrives separately.
// That pending stop token must stay hidden. If it reaches the DeepSeek tool
// parser with skip_special_tokens=false, the parser buffers the entire
// multi-token delta as a possible "<｜...｜>" DSML marker and drops the
// preceding ordinary text at stream end.
std::vector<std::uint32_t> stream_visible_output_token_ids(
    const std::vector<std::uint32_t> &token_ids,
    const std::optional<qvac_grid::GenerationFinishReason> &finish,
    bool no_stop_trim, const std::vector<std::int64_t> &stop_token_ids,
    qvac_grid::NativeDetokenizerManager &detokenizer);
// /generate meta_info.output_token_logprobs / output_top_logprobs:
// [[logprob, token_id, text|null], ...].
std::string generate_logprob_entries_json(
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer, bool with_text, bool top);
// The logprob members of a /generate meta_info (empty when the request did
// not ask for logprobs): input_token_logprobs is always present (empty
// without logprob_start_len), input_top_logprobs / output_top_logprobs when
// top_logprobs_num > 0.
std::string generate_logprob_members(
    const GenerationRequest &request,
    const std::vector<qvac_grid::GenerationEvent::InputTokenLogprob> &inputs,
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer);
void write_response(int socket, const Response &response);

void record_speculative_metrics(HttpMetrics &metrics,
                                const qvac_grid::GenerationResult &result);
// The scheduler's internal state contributes this field to /server_info.  The
// serving benchmark uses its presence to turn each speculative multi-token
// stream delta into per-token ITLs.
std::string server_info_json(const HttpMetrics &metrics, const ServerArgs &options,
                             const GenerationRuntime &runtime);
// http.HTTPStatus(...).name / .phrase for the statuses this server emits.
std::string_view http_status_name(int status);
std::string http_status_phrase(int status);
// The flat error body ({object, message, type, param, code}) of serving-layer
// rejections, HTTP exceptions and request-validation errors.
std::string openai_error_json(int status, std::string_view message,
                              std::string_view type);
// A streaming error chunk: the same body under "error".
std::string streaming_error_json(int status, std::string_view message,
                                 std::string_view type);
// The /generate error body of a bad request.
std::string generate_error_json(std::string_view message);
// The error chunk of a failed /generate stream.
std::string generate_stream_error_json(int status, std::string_view message);
Response error_response(int status, std::string_view message,
                        std::string_view type);
std::optional<int>
terminal_error_status(const qvac_grid::GenerationFinishReason &reason);
// The FINISH_* dict for a runtime finish reason. A matched stop string is
// FINISH_MATCHED_STR; when this server matched it (text_stop), it wins over
// the runtime's reason, which only reports the cancel issued after it.
FinishInfo make_finish_info(const qvac_grid::GenerationFinishReason &reason,
                            std::size_t completion_tokens,
                            const std::optional<std::string> &matched_stop);
// Aborts a generation with an HTTP error. A stream already carries a 200,
// so the caller-provided trailer chunks (error chunk, abort chunk, usage
// chunk) are written before [DONE] instead; otherwise the handler answers
// with the status code.
[[noreturn]] void fail_generation_request(
    int client, bool streaming, int status, std::string message,
    const std::vector<std::string> &stream_payloads);
void write_sse_header(int socket);
void write_chunk(int socket, std::string_view data);
void write_sse(int socket, std::string_view json);
void finish_sse(int socket);
// Ends a typed-event stream (/v1/responses): no [DONE] sentinel.
void finish_sse_events(int socket);
// Answers a failed request: the HTTP error when no stream was started,
// otherwise the endpoint's streaming error chunk followed by [DONE].
void write_failure_response(int socket, const Response &response,
                            std::string_view stream_error_chunk);
bool client_disconnected(int socket);
std::optional<StopMatch>
first_stop_position(std::string_view text,
                    const std::vector<std::string> &stops);
// Stop trimming for the stop-string case: the text is cut before the match,
// or after it when no_stop_trim is set.
std::size_t stop_visible_end(const StopMatch &match, bool no_stop_trim);
std::optional<TextStop>
text_stop(std::string_view text, const GenerationRequest &request,
          const std::optional<qvac_grid::GenerationFinishReason> &finish,
          bool scheduler_stops);
std::size_t safe_stream_prefix(std::string_view text,
                               const std::vector<std::string> &stops);
std::size_t complete_utf8_prefix(std::string_view text);
ChoiceOutput finalize_choice(qvac_grid::GenerationResult result,
                             const GenerationRequest &request,
                             qvac_grid::NativeDetokenizerManager &detokenizer,
                             const std::optional<std::string> &matched_stop,
                             std::size_t stop_token_count,
                             const std::string &stop_trimmed_text);
// Weight-version spans for meta_info. Serving has immutable checkpoint weights
// (no live weight-update endpoint), so one span covers all generated tokens,
// including a matched stop token.
std::string weight_versions_json(std::size_t output_tokens);
std::string weight_version_metadata_json(std::size_t output_tokens);
std::string meta_info_json(const MetaInfo &meta);
MetaInfo choice_meta_info(const GenerationRequest &request,
                          const ChoiceOutput &choice,
                          qvac_grid::NativeDetokenizerManager &detokenizer);
// A /generate output dict (streamed non-incrementally: accumulated text and
// output_ids on every chunk; the same dict is the non-stream response).
std::string generate_chunk_json(std::string_view text,
                                const std::vector<std::uint32_t> &output_ids,
                                const MetaInfo &meta);
std::string generate_response_json(const ChoiceOutput &choice,
                                   const GenerationRequest &request,
                                   qvac_grid::NativeDetokenizerManager &detokenizer);
// The chat message omits absent tool_calls.
std::string chat_message_json(const GenerationRequest &request,
                              const qvac_grid::ParsedAssistantOutput &parsed);
// A ChatCompletionResponseChoice: null fields are kept; hidden_states,
// prompt_token_ids, response_token_ids and meta_info are omitted when unset.
// The engine finish handed to a token-id output parser.
qvac_grid::ChatOutputFinish chat_output_finish(const FinishInfo &finish);
// protocol.ToolCall for a streamed or whole call: id, index, type, function.
std::string chat_tool_call_json(const qvac_grid::ParsedToolCallDelta &call);
// A whole choice through the token-id parser: whole_tool_calls joins each
// call's pieces, indexed in call order, and a natural stop becomes
// tool_calls.
std::string chat_token_choice_json(const ChoiceOutput &choice,
                                   const GenerationRequest &request,
                                   std::size_t index,
                                   qvac_grid::NativeDetokenizerManager &detokenizer);
std::string chat_choice_json(const ChoiceOutput &choice,
                             const GenerationRequest &request,
                             std::size_t index,
                             qvac_grid::NativeDetokenizerManager &detokenizer);
// One completion choice (CompletionResponseChoice).
std::string completion_choice_json(const ChoiceOutput &choice,
                                   const GenerationRequest &request,
                                   std::size_t index,
                                   qvac_grid::NativeDetokenizerManager &detokenizer);
// ChatCompletionResponse / CompletionResponse: metadata is
// weight_version_metadata_json and sglext is popped when unset.
std::string openai_response_json(const std::vector<ChoiceOutput> &choices,
                                 std::string_view model,
                                 const GenerationRequest &request,
                                 qvac_grid::NativeDetokenizerManager &detokenizer);
std::string chat_sse_chunk_json(const GenerationRequest &request,
                                std::string_view model, std::int64_t created,
                                const ChatSseChunk &chunk);
// The finish chunk a chat stream emits per index after the output loop.
std::string chat_finish_chunk_json(const GenerationRequest &request,
                                   std::string_view model, std::int64_t created,
                                   std::size_t index,
                                   const FinishInfo &finish,
                                   bool has_tool_calls);
// A streamed tool-call delta: the first chunk of a call carries the id and
// name, argument deltas carry null.
std::string stream_tool_call_json(const qvac_grid::ParsedToolCallDelta &call);
// A chat chunk in its full pydantic shape, used for content and tool-call
// chunks while tool parsing is active (absent tool_calls omitted, usage null).
std::string chat_pydantic_chunk_json(const GenerationRequest &request,
                                     std::string_view model, std::int64_t created,
                                   std::size_t index,
                                     const std::optional<std::string> &content,
                                     const std::string &tool_call_json,
                                     std::string_view usage = {});
// The stream_options.include_usage chunk (pydantic, choices empty).
std::string chat_usage_chunk_json(const GenerationRequest &request,
                                  std::string_view model, std::int64_t created,
                                  std::size_t prompt_tokens,
                                  std::size_t completion_tokens,
                                  std::size_t cached_tokens,
                                  std::size_t reasoning_tokens);
// One streamed completion chunk: every chunk carries the text delta plus
// finish_reason/matched_stop (set on the terminal chunk).
std::string completion_chunk_json(const GenerationRequest &request,
                                  std::string_view model, std::int64_t created,
                                  std::size_t index, std::string_view text,
                                  const std::string &logprobs,
                                  const FinishInfo *finish,
                                  std::string_view usage = {});
std::string completion_usage_chunk_json(const GenerationRequest &request,
                                        std::string_view model,
                                        std::int64_t created,
                                        std::size_t prompt_tokens,
                                        std::size_t completion_tokens,
                                        std::size_t cached_tokens,
                                        std::size_t reasoning_tokens);
ChatStreamOutput make_chat_stream_output(const GenerationRequest &request);
// The SSE chunks of one engine chunk: a reasoning chunk, a content chunk,
// then one chunk per tool-call piece; the step's logprobs ride on the first.
void write_chat_token_stream_step(int client, const GenerationRequest &request,
                                  std::string_view model, std::int64_t created,
                                  std::size_t index,
                                  ChatStreamOutput &output,
                                  const std::vector<std::uint32_t> &emitted_ids,
                                  const ChoiceOutput *final, std::string logprobs);
void write_chat_stream_step(int client, const GenerationRequest &request,
                            std::string_view model, std::int64_t created,
                            std::size_t index, ChatStreamOutput &output,
                            const std::string &delta,
                            const std::vector<std::uint32_t> &emitted_ids,
                            const ChoiceOutput *final, std::string logprobs);
void serve_generation(int client, GenerationRequest request,
                      std::string_view model, qvac_grid::GenerationRuntime &runtime,
                      RuntimeEventRouter &router,
                      qvac_grid::NativeDetokenizerManager &detokenizer,
                      HttpMetrics &metrics, const ServerArgs &options);
void serve_multiple_generation(
    int client, GenerationRequest request, std::string_view model,
    qvac_grid::GenerationRuntime &runtime, RuntimeEventRouter &router,
    qvac_grid::NativeDetokenizerManager &detokenizer, HttpMetrics &metrics,
    const ServerArgs &options);
// config.json vocab_size (0 when unavailable), the bound sampling parameter
// validation applies to logit_bias keys.
std::int64_t read_vocab_size(const std::filesystem::path &model_directory);
struct ReceivedRequest;
Response serve_tokenize(const Request& request, NativeTokenizerManager& tokenizer,
    const ServingModelAdapter& serving_adapter, const ServerArgs& options,
    const std::string& response_id, std::int64_t vocab_size);

void handle_connection(int client, ReceivedRequest received, std::string_view model,
                       const ServerArgs &options,
                       qvac_grid::NativeTokenizerManager &tokenizer,
                       qvac_grid::NativeDetokenizerManager &detokenizer,
                       const qvac_grid::ServingModelAdapter &serving_adapter,
                       qvac_grid::GenerationRuntime &runtime,
                       RuntimeEventRouter &router, HttpMetrics &metrics,
                       std::int64_t vocab_size);
void convert_chat_request(const Request &request,
                          const qvac_grid::json::Value::Object &root,
                          qvac_grid::NativeTokenizerManager &tokenizer,
                          const qvac_grid::ServingModelAdapter &serving_adapter,
                          const qvac_grid::ChatParsers &parsers,
                          std::uint32_t context_length, std::int64_t vocab_size,
                          const RequestCapabilities &capabilities,
                          GenerationRequest &result);
void convert_completion_request(const qvac_grid::json::Value::Object &root,
                                qvac_grid::NativeTokenizerManager &tokenizer,
                                std::int64_t vocab_size, GenerationRequest &result);
} // namespace qvac_grid::http
