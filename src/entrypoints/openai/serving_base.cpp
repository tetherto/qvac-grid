#include "protocol.h"
#include "serving_responses.h"
#include "qvac_grid/multimodal/multimodal.h"
#include <iostream>

namespace qvac_grid::http {
// Keep HTTP dispatch with the common serving adapter, so the tokenizer's
// CPU-only implementation does not depend on socket/streaming transport.
Response serve_tokenize(const Request& request, NativeTokenizerManager& tokenizer,
    const ServingModelAdapter& serving_adapter, const ServerArgs& options,
    const std::string& response_id, std::int64_t vocab_size) {
  const qvac_grid::OpenAIServingTokenize serving(
      tokenizer.tokenizer(), options.model_path, options.context_length, vocab_size);
  const auto chat = [&](const qvac_grid::json::Value&) {
    Request chat_request = request;
    chat_request.path = "/v1/chat/completions";
    // Keep the client's function/schema key order: it changes the rendered
    // prompt tokens.
    chat_request.body = request.body;
    RequestCapabilities capabilities;
    capabilities.parsers = qvac_grid::ChatParsers{options.reasoning_parser, options.tool_call_parser};
    capabilities.tokenize_only = true;
    return parse_generation_request(chat_request, tokenizer, serving_adapter,
        response_id, options.context_length, vocab_size, capabilities).prompt_token_ids;
  };
  try {
    const auto body = parse_tokenize_body(request.body, (request.path == "/v1/tokenize" || request.path == "/tokenize"));
    return {200, "OK", (request.path == "/v1/tokenize" || request.path == "/tokenize")
        ? serving.tokenize(body, chat) : serving.detokenize(body)};
  } catch (const ServingTokenizeError& error) {
    std::string message = error.what();
    if (request.path == "/tokenize" || request.path == "/detokenize") {
      const std::string original = "Endpoint: POST /v1" + request.path;
      if (const auto offset = message.find(original); offset != message.npos)
        message.replace(offset, original.size(), "Endpoint: POST " + request.path);
    }
    return error_response(error.status, message, error.type);
  }
}

// `context_length` is the server's --context-length; `vocab_size` is
// config.json vocab_size.
GenerationRequest
parse_generation_request(const Request &input_request,
                         qvac_grid::NativeTokenizerManager &tokenizer,
                         const qvac_grid::ServingModelAdapter &serving_adapter,
                         std::string request_id,
                         std::uint32_t context_length,
                         std::int64_t vocab_size,
                         RequestCapabilities capabilities) {
  if (input_request.path == "/v1/responses") {
    // The Responses request becomes a chat request, served by the chat path.
    (void)qvac_grid::json::parse(input_request.body);  // malformed JSON first
    const qvac_grid::ChatParsers parsers = capabilities.parsers.value_or(qvac_grid::ChatParsers{});
    std::shared_ptr<ResponsesRequestState> state;
    Request chat_request = input_request;
    chat_request.path = "/v1/chat/completions";
    chat_request.body = convert_responses_request(input_request.body, serving_adapter, parsers,
                                                  capabilities.served_model_name, state);
    GenerationRequest result;
    const std::uint32_t num_reserved_tokens = capabilities.num_reserved_tokens;
    try {
      result = parse_generation_request(chat_request, tokenizer, serving_adapter,
                                        std::move(request_id), context_length, vocab_size,
                                        std::move(capabilities));
    } catch (const ResponsesHttpError &) {
      throw;
    } catch (const std::invalid_argument &error) {
      // create_responses: a preprocessing ValueError is reported as
      // f"{e} {e.__cause__}"; the input-length checks are raised later, by
      // the tokenizer manager, as the bare message.
      const std::string_view message(error.what());
      const bool length_check = message.starts_with("The input (");
      throw ResponsesHttpError(400, length_check ? std::string(message)
                                                 : std::string(message) + " None");
    }
    finish_responses_request(result, std::move(state), context_length, num_reserved_tokens);
    return result;
  }
  Request request = input_request;
  if (request.path == "/v1/chat/completions")
    request.body = serving_adapter.apply_chat_defaults(request.body);
  // Keep the parsed value alive while references into its object tree are
  // used. Binding directly to parse(...).object() leaves a dangling reference.
  const qvac_grid::json::Value root_value = capabilities.tokenize_only
      ? normalize_tokenize_chat_request(qvac_grid::json::parse(request.body))
      : qvac_grid::json::parse(request.body);
  const auto &root = root_value.object();
  if (!capabilities.tokenize_only) {
    validate_request_features(root, request.path == "/generate", vocab_size);
    if (const auto* kwargs = optional(root, "chat_template_kwargs");
        kwargs && !kwargs->is_null())
      if (const auto* spaces = optional(kwargs->object(), "spaces_between_special_tokens");
          spaces && !spaces->is_null())
        throw std::invalid_argument("spaces_between_special_tokens is not supported by the native runtime");
  }
  const qvac_grid::json::Value::Object *constraint_values = &root;
  const qvac_grid::ChatParsers parsers = capabilities.parsers.value_or(qvac_grid::ChatParsers{});
  // Split a batch into single requests, taking element i of every per-item list
  // field.
  if (request.path == "/generate") {
    // Validate the original JSON before normalizing batch items: json_text
    // can turn an integral float into an integer during that round trip.
    // n is validated before any input or parallel sample is expanded.
    const auto validate_n = [&](const json::Value::Object& params) {
      const auto* n = optional(params, "n");
      return parse_sample_n(n ? *n : json::Value(std::int64_t{1}),
                            capabilities.max_batch_reqs_per_http_req);
    };
    if (const auto* params = optional(root, "sampling_params");
        params && params->is_array()) {
      std::optional<std::uint32_t> first;
      for (const auto& item : params->array()) {
        const auto n = validate_n(item.object());
        if (first && *first != n)
          throw std::invalid_argument(
              "The parallel_sample_num should be the same for all samples in sample params.");
        first = n;
      }
    } else if (params && params->is_object()) {
      validate_n(params->object());
    }
    const auto *ids = optional(root, "input_ids");
    const auto *texts = optional(root, "text");
    std::size_t batch = 0;
    if (ids != nullptr && ids->is_array() && !ids->array().empty() &&
        ids->array().front().is_array())
      batch = ids->array().size();
    else if (texts != nullptr && texts->is_array())
      batch = texts->array().size();
    if (batch > 0) {
      static constexpr std::string_view kPerItem[] = {
          "sampling_params", "return_logprob", "logprob_start_len",
          "top_logprobs_num", "return_text_in_logprobs"};
      std::vector<std::string> ids(batch);
      for (auto& id : ids) id = uuid4_hex();
      ids = qvac_grid::normalize_generate_request_ids(optional(root, "rid"), std::move(ids), true);
      GenerationRequest result;
      for (std::size_t index = 0; index < batch; ++index) {
        qvac_grid::json::Value::Object item = root;
        item["rid"] = qvac_grid::json::Value(ids[index]);
        for (const auto key : {"image_data", "video_data"}) {
          if (auto it=item.find(key); it!=item.end() && it->second.is_array()) {
            if (it->second.array().size()!=batch)
              throw std::invalid_argument(std::string("batched ")+key+" must have one ordered media list per prompt");
            auto media=it->second.array()[index];it->second=std::move(media);
          }
        }
        // Copy the element out before replacing the list that owns it.
        for (const auto key : {"input_ids", "text"})
          if (const auto found = item.find(key); found != item.end()) {
            qvac_grid::json::Value element = found->second.array().at(index);
            found->second = std::move(element);
          }
        for (const auto key : kPerItem)
          if (const auto found = item.find(key);
              found != item.end() && found->second.is_array()) {
            if (found->second.array().size() != batch)
              throw std::invalid_argument(std::string(key) +
                                          " must have one entry per prompt");
            qvac_grid::json::Value element = found->second.array()[index];
            found->second = std::move(element);
          }
        Request single = request;
        single.body = json_text(qvac_grid::json::Value(std::move(item)));
        result.batch_items.push_back(parse_generation_request(
            single, tokenizer, serving_adapter, ids[index],
            context_length, vocab_size, capabilities));
        if (result.batch_items.back().candidate_count !=
            result.batch_items.front().candidate_count)
          throw std::invalid_argument(
              "The parallel_sample_num should be the same for all samples in "
              "sample params.");
      }
      GenerationRequest head = result.batch_items.front();
      head.request_id = std::move(request_id);
      head.batch_items = std::move(result.batch_items);
      return head;
    }
  }
  GenerationRequest result;
  std::uint32_t generate_samples = 1;
  result.request_id = std::move(request_id);
  if (request.path == "/generate")
    result.request_id = qvac_grid::normalize_generate_request_ids(
        optional(root, "rid"), {result.request_id}, false).front();
  result.stream = optional_bool(root, "stream", false);
  if (const auto *v = optional(root, "n")) {
    result.candidate_count = request.path == "/generate"
        ? json_count(*v, "n") : parse_openai_n(*v);
    if (result.candidate_count == 0)
      throw std::invalid_argument("n must be at least 1");
  }
  if (const auto *stream_options = optional(root, "stream_options"); stream_options && !stream_options->is_null()) {
    const auto& options = stream_options->object();
    const auto* include = optional(options, "include_usage");
    const auto* continuous = optional(options, "continuous_usage_stats");
    result.stream_include_usage = include && !include->is_null() && include->boolean();
    result.stream_continuous_usage = continuous && !continuous->is_null() && continuous->boolean();
  }
  if (const auto *v = optional(root, "priority"))
    result.priority = v->integer();
  // routed_dp_rank, or the deprecated data_parallel_rank.
  if (const auto *v = optional(root, "routed_dp_rank"); v && !v->is_null())
    result.routed_dp_rank = v->integer();
  if (const auto *v = optional(root, "data_parallel_rank"); v && !v->is_null()) {
    std::cerr << "'data_parallel_rank' is deprecated, use 'routed_dp_rank' instead.\n";
    if (!result.routed_dp_rank) result.routed_dp_rank = v->integer();
  }
  // TokenizerManager: rank 0 without DP is ignored; others must be in range.
  if (result.routed_dp_rank) {
    if (capabilities.num_dp_ranks <= 1 && *result.routed_dp_rank == 0)
      result.routed_dp_rank.reset();
    else if (*result.routed_dp_rank < 0 || *result.routed_dp_rank >= capabilities.num_dp_ranks)
      throw std::invalid_argument("routed_dp_rank=" + std::to_string(*result.routed_dp_rank) +
          " out of range [0, " + std::to_string(capabilities.num_dp_ranks) + ")");
  }
  result.cacheable = optional_bool(root, "cacheable", true);
  if (request.path == "/v1/chat/completions") {
    convert_chat_request(request, root, tokenizer, serving_adapter, parsers,
                         context_length, vocab_size, capabilities, result);
    if (capabilities.tokenize_only) return result;
  } else if (request.path == "/v1/completions") {
    convert_completion_request(root, tokenizer, vocab_size, result);
  } else {
    result.endpoint = EndpointKind::Generate;
    result.image_data=collect_generate_media(root_value);
    if (result.candidate_count != 1)
      throw std::invalid_argument("/generate does not define n; use sampling_params.n");
    if (const auto *ids = optional(root, "input_ids"))
      result.prompt_token_ids = parse_token_ids(*ids, "input_ids");
    else if (const auto *text = optional(root, "text"))
      result.prompt_token_ids = tokenizer.encode(text->string());
    else
      throw std::invalid_argument("/generate requires text or input_ids");
    // max_new_tokens defaults to 128; sampling defaults are the request-level
    // ones (temperature/top_p 1.0).
    result.requested_max_new_tokens = 128;
    result.sampling.defaults_source = qvac_grid::SamplingDefaultsSource::OpenAI;
    if (const auto *params = optional(root, "sampling_params")) {
      const auto &values = params->object();
      validate_request_features(values, true, vocab_size);
      constraint_values = &values;
      if (const auto *v = optional(values, "max_new_tokens");
          v != nullptr && !v->is_null())
        result.requested_max_new_tokens = json_count(*v, "max_new_tokens");
      else if (v != nullptr && v->is_null())
        result.requested_max_new_tokens.reset();
      result.stream = optional_bool(values, "stream", result.stream);
      parse_sampling(values, result, vocab_size);
      // n: the number of parallel samples.
      if (const auto *n = optional(values, "n"))
        generate_samples = parse_sample_n(*n, capabilities.max_batch_reqs_per_http_req);
    }
    generate_samples = parse_sample_n(json::Value(static_cast<std::int64_t>(generate_samples)),
        capabilities.max_batch_reqs_per_http_req);
    // /generate carries return_logprob, top_logprobs_num, logprob_start_len and
    // return_text_in_logprobs at the top level.
    result.return_logprobs = optional_bool(root, "return_logprob", false);
    if (const auto *v = optional(root, "top_logprobs_num"); v != nullptr &&
                                                            !v->is_null())
      result.top_logprobs = json_count(*v, "top_logprobs_num");
    result.return_text_in_logprobs =
        optional_bool(root, "return_text_in_logprobs", false);
    if (const auto *v = optional(root, "logprob_start_len"))
      result.logprob_start_len = parse_logprob_start_len(*v, result.return_logprobs);
    // logprob_start_len is ignored without return_logprob and may not pass the
    // prompt.
    if (!result.return_logprobs)
      result.logprob_start_len = -1;
    if (!result.image_data.empty()) {
      if (capabilities.image_speculation && capabilities.image_speculative_mode!=qvac_grid::ImageSpeculativeMode::PrefillOnly) throw std::invalid_argument("image inputs with NEXTN/EAGLE are unsupported");
      if (!capabilities.mm_processor) throw std::invalid_argument("selected model/configuration has no qualified image serving path");
      result.mm_inputs=capabilities.mm_processor->process(result.prompt_token_ids,result.image_data);
      result.prompt_token_ids.assign(result.mm_inputs->input_ids.begin(),result.mm_inputs->input_ids.end());
    }
    const auto prompt_length =
        static_cast<std::int64_t>(result.prompt_token_ids.size());
    if (result.logprob_start_len > prompt_length)
      throw std::invalid_argument(
          "req.logprob_start_len=" + std::to_string(result.logprob_start_len) +
          " is higher than the number of input tokens "
          "len(req.origin_input_ids)=" +
          std::to_string(prompt_length) +
          ". Please use a smaller logprob_start_len.");
    if (result.logprob_start_len >= 0 &&
        result.logprob_start_len < prompt_length && !capabilities.input_logprobs)
      throw std::invalid_argument(
          "logprob_start_len must be -1: this model's native runtime does not "
          "compute input (prompt) logprobs");
  }
  if (result.endpoint != EndpointKind::Generate)
    result.candidate_count = parse_sample_n(
        json::Value(static_cast<std::int64_t>(result.candidate_count)),
        capabilities.max_batch_reqs_per_http_req);
  result.sampling.return_logprobs = result.return_logprobs;
  if (result.endpoint==EndpointKind::ChatCompletion && !result.image_data.empty()) {
    if (capabilities.image_speculation && capabilities.image_speculative_mode!=qvac_grid::ImageSpeculativeMode::PrefillOnly) throw std::invalid_argument("image inputs with NEXTN/EAGLE are unsupported");
    if (!capabilities.mm_processor) throw std::invalid_argument("selected model/configuration has no qualified image serving path");
    result.mm_inputs=capabilities.mm_processor->process(result.prompt_token_ids,result.image_data);
    result.prompt_token_ids.assign(result.mm_inputs->input_ids.begin(),result.mm_inputs->input_ids.end());
  }
  result.sampling.top_logprobs = result.top_logprobs;
  // tokenizer_manager._validate_one_request.
  const std::size_t input_token_num =
      result.prompt_token_ids.size() + capabilities.num_reserved_tokens;
  if (input_token_num >= context_length)
    throw std::invalid_argument(
        "The input (" + std::to_string(input_token_num) +
        " tokens) is longer than the model's context length (" +
        std::to_string(context_length) + " tokens).");
  if (result.requested_max_new_tokens) {
    const std::uint64_t total =
        static_cast<std::uint64_t>(*result.requested_max_new_tokens) +
        input_token_num;
    if (total > context_length)
      throw std::invalid_argument(
          "Requested token count exceeds the model's maximum context length "
          "of " + std::to_string(context_length) +
          " tokens. You requested a total of " + std::to_string(total) +
          " tokens: " + std::to_string(input_token_num) +
          " tokens from the input messages and " +
          std::to_string(*result.requested_max_new_tokens) +
          " tokens for the completion. Please reduce the number of tokens in "
          "the input messages or the completion to fit within the limit.");
    result.max_new_tokens = *result.requested_max_new_tokens;
  } else {
    // init_req_max_new_tokens with max_new_tokens=None:
    // min(1 << 30, max_req_len - input_len - 1) where max_req_len is
    // context_len - 1 (the KV-pool bound is enforced by the worker).
    result.max_new_tokens = static_cast<std::uint32_t>(std::max<std::int64_t>(
        0, static_cast<std::int64_t>(context_length) - 1 -
               static_cast<std::int64_t>(result.prompt_token_ids.size()) - 1));
  }

  const auto set_constraint = [&](GenerationRequest::ConstraintKind kind,
                                  std::string value) {
    if (result.constraint_kind != GenerationRequest::ConstraintKind::None)
      throw std::invalid_argument(
          "only one of json_schema, regex, grammar/ebnf, or response_format "
          "may be specified");
    if (value.find('\0') != std::string::npos)
      throw std::invalid_argument(
          "grammar constraints cannot contain NUL bytes");
    result.constraint_kind = kind;
    result.constraint = std::move(value);
  };
  if (const auto *v = optional(*constraint_values, "json_schema"))
    set_constraint(GenerationRequest::ConstraintKind::JsonSchema,
                   v->is_string() ? v->string() : serialize_json(*v));
  if (const auto *v = optional(*constraint_values, "regex"))
    set_constraint(GenerationRequest::ConstraintKind::Regex, v->string());
  if (const auto *v = optional(*constraint_values, "grammar"))
    set_constraint(GenerationRequest::ConstraintKind::Grammar, v->string());
  if (const auto *v = optional(*constraint_values, "ebnf"))
    set_constraint(GenerationRequest::ConstraintKind::Grammar, v->string());
  if (const auto *format = optional(*constraint_values, "response_format");
      format != nullptr && !format->is_null()) {
    const auto &object = format->object();
    const std::string type = object.at("type").string();
    if (type == "text") {
    } else if (type == "json_object") {
      set_constraint(GenerationRequest::ConstraintKind::JsonSchema,
                     R"({"type":"object"})");
    } else if (type == "json_schema") {
      const auto &wrapper = object.at("json_schema").object();
      const auto *schema = optional(wrapper, "schema");
      if (schema == nullptr)
        throw std::invalid_argument("response_format.json_schema.schema is required");
      // convert_json_schema_to_str: json.dumps of the schema dict, which keeps
      // the client's key order (XGrammar emits properties in that order).
      std::string schema_text = serialize_json(*schema);
      if (constraint_values == &root)
        if (const auto raw_format = raw_json_member(request.body, "response_format"))
          if (const auto raw_wrapper = raw_json_member(*raw_format, "json_schema"))
            if (const auto raw_schema = raw_json_member(*raw_wrapper, "schema"))
              schema_text = qvac_grid::detail::PythonJsonRoundTrip::normalize(*raw_schema);
      set_constraint(GenerationRequest::ConstraintKind::JsonSchema,
                     std::move(schema_text));
    } else
      throw std::invalid_argument("unsupported response_format type: " + type);
  }
  // tool_choice auto is only constrained when a tool is strict or
  // SGLANG_TOOL_STRICT_LEVEL >= FUNCTION; level >= PARAMETER additionally forces
  // strict=True on every tool.
  const int strict_level = result.tools.empty() ? 0 : tool_strict_level();
  const bool strict_auto =
      result.tool_choice == GenerationRequest::ToolChoice::Auto &&
      !result.tools.empty() &&
      (strict_level >= 1 ||
       std::any_of(result.tools.begin(), result.tools.end(),
                   [](const auto &tool) { return tool.strict.value_or(false); }));
  qvac_grid::ToolCallConstraint tool_constraint;
  tool_constraint.tools = result.tools;
  tool_constraint.tool_choice = result.tool_choice;
  tool_constraint.named_tool = result.named_tool;
  tool_constraint.parallel_tool_calls = result.parallel_tool_calls;
  tool_constraint.force_strict = strict_level >= 2;
  const qvac_grid::BaseFormatDetector *tool_format =
      qvac_grid::chat_tool_call_detector(parsers);
  if (tool_format != nullptr && !result.tools.empty() &&
      result.tool_choice != GenerationRequest::ToolChoice::None &&
      tool_format->uses_full_assistant_grammar(tool_constraint)) {
    // The format's grammar over the whole turn. An explicit output
    // constraint takes precedence over it.
    if (result.constraint_kind != GenerationRequest::ConstraintKind::None) {
      std::cerr << "Constrained decoding is not compatible with tool calls.\n";
    } else {
      // The turn opens in reasoning unless chat_template_kwargs.enable_thinking
      // is set and false.
      bool thinking = true;
      if (const auto *kwargs = optional(root, "chat_template_kwargs"); kwargs && kwargs->is_object())
        if (const auto *flag = optional(kwargs->object(), "enable_thinking"); flag && !flag->is_null())
          thinking = json_truthy(*flag);
      try {
        result.constraint = tool_format->full_assistant_grammar(tool_constraint, thinking);
        result.constraint_kind = GenerationRequest::ConstraintKind::FullAssistantGrammar;
      } catch (const std::exception &error) {
        std::cerr << "Error getting structure constraint: " << error.what() << '\n';
      }
    }
  } else if ((tool_format != nullptr || !result.tools.empty()) &&
             (result.tool_choice == GenerationRequest::ToolChoice::Required ||
              result.tool_choice == GenerationRequest::ToolChoice::Named ||
              strict_auto)) {
    const bool forced = result.tool_choice != GenerationRequest::ToolChoice::Auto;
    // A format without a structural tag constrains required and named calls
    // with the JSON-array schema and leaves strict automatic calls free.
    const bool structural = tool_format != nullptr && tool_format->supports_structural_tag();
    if ((structural || forced) &&
        result.constraint_kind != GenerationRequest::ConstraintKind::None)
      throw std::invalid_argument(
          "required/named/strict tool constraints cannot be combined with "
          "response_format, json_schema, regex, or grammar");
    if (structural) {
      result.constraint = qvac_grid::tool_call_structural_tag(parsers, tool_constraint);
      result.sampling.constraint_kind = "structural_tag";
    } else if (forced) {
      set_constraint(GenerationRequest::ConstraintKind::JsonSchema,
                     qvac_grid::tool_call_json_schema(tool_constraint));
    }
    result.sampling.constraint = result.constraint;
  }
  switch (result.constraint_kind) {
  case GenerationRequest::ConstraintKind::None:
    break;
  case GenerationRequest::ConstraintKind::JsonSchema:
    result.sampling.constraint_kind = "json_schema";
    break;
  case GenerationRequest::ConstraintKind::Regex:
    result.sampling.constraint_kind = "regex";
    break;
  case GenerationRequest::ConstraintKind::Grammar:
    result.sampling.constraint_kind = "grammar";
    break;
  case GenerationRequest::ConstraintKind::FullAssistantGrammar:
    result.sampling.constraint_kind = "full_assistant_ebnf";
    break;
  }
  result.sampling.constraint = result.constraint;
  // max_new_tokens=0 is a prefill-only /generate request where the runtime
  // supports it.
  if (result.max_new_tokens == 0 &&
      !(result.endpoint == EndpointKind::Generate && capabilities.prefill_only))
    throw std::invalid_argument(
        "maximum generated-token count must be positive");
  if (result.endpoint == EndpointKind::Generate)
    result.candidate_count = generate_samples;
  if (result.sampling.min_new_tokens > result.max_new_tokens)
    throw std::invalid_argument("min_new_tokens must be in [0, max_new_tokens(" +
        std::to_string(result.max_new_tokens) + ")], got " +
        std::to_string(result.sampling.min_new_tokens) + ".");
  return result;
}

// uuid.uuid4().hex: 32 lowercase hex digits carrying the RFC 4122 version 4 /
// variant 1 bits. This is the rid that every response echoes as its id.


// Aborts a generation with an HTTP error. A stream already carries a 200,
// so the caller-provided trailer chunks (error chunk, abort chunk, usage
// chunk) are written before [DONE] instead; otherwise the handler answers
// with the status code.
[[noreturn]] void fail_generation_request(
    int client, bool streaming, int status, std::string message,
    const std::vector<std::string> &stream_payloads) {
  if (streaming) {
    for (const auto &payload : stream_payloads)
      write_sse(client, payload);
    finish_sse(client);
  }
  throw GenerationHttpError(status, std::move(message), streaming);
}
std::optional<StopMatch>
first_stop_position(std::string_view text,
                    const std::vector<std::string> &stops) {
  std::optional<StopMatch> result;
  for (const auto &stop : stops) {
    const std::size_t position = text.find(stop);
    if (position != std::string_view::npos &&
        (!result || position < result->position))
      result = StopMatch{position, stop.size()};
  }
  return result;
}
// Stop trimming for the stop-string case: the text is cut before the match, or
// after it when no_stop_trim is set.
std::size_t stop_visible_end(const StopMatch &match, bool no_stop_trim) {
  return no_stop_trim ? match.position + match.length : match.position;
}
std::optional<TextStop>
text_stop(std::string_view text, const GenerationRequest &request,
          const std::optional<qvac_grid::GenerationFinishReason> &finish,
          bool scheduler_stops) {
  if (scheduler_stops) {
    if (!finish || !finish->matched_str)
      return std::nullopt;
    const std::string &matched = *finish->matched_str;
    const std::size_t position = text.find(matched);
    if (position == std::string_view::npos)
      return TextStop{text.size(), matched};
    return TextStop{stop_visible_end({position, matched.size()}, request.no_stop_trim),
                    matched};
  }
  const auto stop = first_stop_position(text, request.sampling.stop_strs);
  if (!stop)
    return std::nullopt;
  return TextStop{stop_visible_end(*stop, request.no_stop_trim),
                  std::string(text.substr(stop->position, stop->length))};
}

std::size_t safe_stream_prefix(std::string_view text,
                               const std::vector<std::string> &stops) {
  std::size_t hold = 0;
  for (const auto &stop : stops) {
    if (stop.empty())
      continue;
    const std::size_t maximum = std::min(text.size(), stop.size() - 1);
    for (std::size_t length = maximum; length > hold; --length) {
      if (text.substr(text.size() - length) ==
          std::string_view(stop).substr(0, length)) {
        hold = length;
        break;
      }
    }
  }
  return text.size() - hold;
}

std::size_t complete_utf8_prefix(std::string_view text) {
  const std::size_t visible = text.size();
  std::size_t cursor = 0;
  while (cursor < visible) {
    const auto first = static_cast<unsigned char>(text[cursor]);
    std::size_t width = 1;
    if (first >= 0xf0 && first <= 0xf4)
      width = 4;
    else if (first >= 0xe0 && first <= 0xef)
      width = 3;
    else if (first >= 0xc2 && first <= 0xdf)
      width = 2;
    if (cursor + width > visible) break;
    bool complete = true;
    for (std::size_t offset = 1; offset < width; ++offset)
      complete &= (static_cast<unsigned char>(text[cursor + offset]) & 0xc0) ==
                  0x80;
    if (!complete) break;
    cursor += width;
  }
  return cursor;
}
ChoiceOutput finalize_choice(qvac_grid::GenerationResult result,
                             const GenerationRequest &request,
                             qvac_grid::NativeDetokenizerManager &detokenizer,
                             const std::optional<std::string> &matched_stop,
                             std::size_t stop_token_count,
                             const std::string &stop_trimmed_text) {
  ChoiceOutput choice;
  if (matched_stop) {
    // The scheduler finishes at the token completing the stop string; a
    // runtime cancelled by this server stops a few tokens later, so drop the
    // overshoot (none when the runtime matched the stop string itself).
    if (result.output_token_ids.size() > stop_token_count)
      result.output_token_ids.resize(stop_token_count);
    if (result.output_logprobs.size() > stop_token_count)
      result.output_logprobs.resize(stop_token_count);
    result.finish_reason = qvac_grid::GenerationFinishReason{
        qvac_grid::GenerationFinishReasonKind::Stop, std::nullopt, {}};
  }
  choice.visible_output_ids = visible_output_token_ids(
      result.output_token_ids, result.finish_reason, request.no_stop_trim);
  // The runtime's text always uses skip_special_tokens=True; re-decode with
  // the request's flag after detokenizer_manager-style stop trimming.
  result.text = matched_stop ? stop_trimmed_text
                             : detokenizer.decode(choice.visible_output_ids,
                                                  request.skip_special_tokens);
  choice.completion_tokens = result.output_token_ids.size();
  choice.reasoning_tokens =
      reasoning_token_count(result.output_token_ids, request.think_end_ids);
  choice.cached_tokens =
      result.radix_prefix_tokens > 0
          ? static_cast<std::size_t>(result.radix_prefix_tokens)
          : 0;
  choice.e2e_latency = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - request.received)
                           .count();
  if (result.finish_reason)
    choice.finish = make_finish_info(*result.finish_reason,
                                     choice.completion_tokens, matched_stop);
  else {
    choice.finish.type = FinishInfo::Type::Length;
    choice.finish.length = choice.completion_tokens;
  }
  choice.result = std::move(result);
  return choice;
}

void serve_generation(int client, GenerationRequest request,
                      std::string_view model, qvac_grid::GenerationRuntime &runtime,
                      RuntimeEventRouter &router,
                      qvac_grid::NativeDetokenizerManager &detokenizer,
                      HttpMetrics &metrics, const ServerArgs &options) {
  const auto channel = router.register_request(request.request_id);
  bool submitted = false;
  bool terminal_received = false;
  bool result_collected = false;
  const bool scheduler_stops = runtime.evaluates_stop_strings();
  std::unique_ptr<ResponsesStream> responses_stream;
  try {
    qvac_grid::GenerationRequest work;
    work.request_id = request.request_id;
    work.prompt_token_ids = request.prompt_token_ids;
    work.mm_inputs = request.mm_inputs;
    work.max_new_tokens = request.max_new_tokens;
    work.sampling = request.sampling;
    work.priority = request.priority;
    work.routed_dp_rank = request.routed_dp_rank;
    work.cacheable = request.cacheable;
    work.stream = request.stream;
    work.logprob_start_len = request.logprob_start_len;
    intake_wait();
    (void)runtime.submit_token_ids(std::move(work));
    intake_release();
    submitted = true;
    const bool chat = request.endpoint == EndpointKind::ChatCompletion;
    const bool generate = request.endpoint == EndpointKind::Generate;
    const bool responses = request.endpoint == EndpointKind::Responses;
    // Both OpenAI endpoints stamp one `created` for the entire stream.
    const std::int64_t created = unix_seconds();
    const std::size_t prompt_tokens = request.prompt_token_ids.size();
    if (request.stream)
      write_sse_header(client);
    if (request.stream && responses) {
      responses_stream = std::make_unique<ResponsesStream>(client, request, created);
      responses_stream->begin();
    }
    std::string emitted_text;
    std::string complete_text;
    std::string stop_trimmed_text;
    std::vector<std::uint32_t> emitted_ids;
    std::vector<std::uint32_t> decoded_visible_ids;
    bool matched_text_stop = false;
    std::size_t text_stop_position = 0;
    std::optional<std::string> matched_stop_string;
    std::size_t stop_token_count = 0;
    std::size_t tokens_seen = 0;
    bool first_chunk = true;
    std::optional<ChoiceOutput> final;
    ChatStreamOutput output_parser;
    if (request.stream && (chat || responses))
      output_parser = make_chat_stream_output(request);
    const auto elapsed_seconds = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           request.received)
          .count();
    };
    // Streaming failures: /generate yields the aborted output as an ordinary
    // chunk whose finish_reason carries the status; the OpenAI streams yield
    // the error chunk and still fall through to the usage chunk.
    const auto fail = [&](int status, std::string message) {
      std::vector<std::string> payloads;
      if (responses_stream) {
        // responses_stream_generator: a failure mid-stream is
        // response.failed, and the event stream ends.
        responses_stream->fail(message);
        throw GenerationHttpError(status, std::move(message), true);
      }
      if (request.stream) {
        if (generate) {
          MetaInfo meta;
          meta.id = request.request_id;
          FinishInfo abort;
          abort.type = FinishInfo::Type::Abort;
          abort.message = message;
          abort.status_code = status;
          meta.finish = abort;
          meta.prompt_tokens = prompt_tokens;
          meta.completion_tokens = tokens_seen;
          meta.reasoning_tokens =
              reasoning_token_count(emitted_ids, request.think_end_ids);
          meta.e2e_latency = elapsed_seconds();
          if (first_chunk)
            meta.response_sent_to_client_ts = unix_seconds_realtime();
          payloads.push_back(
              generate_chunk_json(emitted_text, emitted_ids, meta));
        } else {
          payloads.push_back(
              streaming_error_json(status, message, http_status_name(status)));
          if (request.stream_include_usage) {
            const std::size_t reasoning_tokens =
                reasoning_token_count(emitted_ids, request.think_end_ids);
            payloads.push_back(
                chat ? chat_usage_chunk_json(request, model, created, prompt_tokens,
                                             tokens_seen, 0, reasoning_tokens)
                     : completion_usage_chunk_json(request, model, created,
                                                   prompt_tokens, tokens_seen,
                                                   0, reasoning_tokens));
          }
        }
      }
      fail_generation_request(client, request.stream, status,
                              std::move(message), payloads);
    };
    auto last_runtime_event = std::chrono::steady_clock::now();
    while (true) {
      if (client_disconnected(client)) {
        (void)runtime.cancel(request.request_id);
        throw std::runtime_error("HTTP client disconnected");
      }
      auto event = channel->wait(std::chrono::milliseconds(50));
      if (!event) {
        if (options.stream_idle_timeout_seconds > 0.0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          last_runtime_event)
                    .count() >= options.stream_idle_timeout_seconds) {
          (void)runtime.cancel(request.request_id);
          fail(503, "Request stream idle timeout reached.");
        }
        continue;
      }
      last_runtime_event = std::chrono::steady_clock::now();
      terminal_received = event->finish_reason.has_value();
      if (terminal_received && !matched_text_stop) {
        if (const auto status = terminal_error_status(*event->finish_reason))
          fail(*status, event->finish_reason->message.empty()
                            ? "Generation failed."
                            : event->finish_reason->message);
      }
      std::vector<std::uint32_t> visible_ids =
          stream_visible_output_token_ids(
              event->accumulated_token_ids, event->finish_reason,
              request.no_stop_trim, request.sampling.stop_token_ids,
              detokenizer);
      const bool extends_decoded_prefix =
          visible_ids.size() >= decoded_visible_ids.size() &&
          std::equal(decoded_visible_ids.begin(), decoded_visible_ids.end(),
                     visible_ids.begin());
      if (extends_decoded_prefix) {
        complete_text += detokenizer.decode(
            std::span<const std::uint32_t>(visible_ids).subspan(
                decoded_visible_ids.size()),
            request.skip_special_tokens);
      } else {
        // A terminal stop trim can remove a token which an earlier event
        // exposed. Re-decode that uncommon corrected prefix exactly.
        complete_text =
            detokenizer.decode(visible_ids, request.skip_special_tokens);
      }
      decoded_visible_ids = std::move(visible_ids);
      if (!matched_text_stop) {
        if (const auto stop = text_stop(complete_text, request,
                                        event->finish_reason, scheduler_stops)) {
          matched_text_stop = true;
          text_stop_position = stop->visible_end;
          matched_stop_string = stop->matched;
          stop_trimmed_text = complete_text.substr(0, text_stop_position);
          stop_token_count = event->accumulated_token_ids.size();
          if (!terminal_received)
            (void)runtime.cancel(request.request_id);
        }
      }
      tokens_seen = matched_text_stop
                        ? std::min(stop_token_count,
                                   event->accumulated_token_ids.size())
                        : event->accumulated_token_ids.size();
      emitted_ids.assign(event->accumulated_token_ids.begin(),
                         event->accumulated_token_ids.begin() +
                             static_cast<std::ptrdiff_t>(tokens_seen));
      if (terminal_received) {
        final = finalize_choice(runtime.wait(request.request_id), request,
                                detokenizer, matched_stop_string,
                                stop_token_count, stop_trimmed_text);
        result_collected = true;
      }
      if (request.stream) {
        const std::size_t candidate_visible =
            matched_text_stop ? text_stop_position
            : terminal_received
                ? complete_text.size()
                : safe_stream_prefix(complete_text, request.sampling.stop_strs);
        const std::size_t visible = complete_utf8_prefix(
            std::string_view(complete_text).substr(0, candidate_visible));
        std::string delta;
        if (visible > emitted_text.size())
          delta = complete_text.substr(emitted_text.size(),
                                       visible - emitted_text.size());
        emitted_text = complete_text.substr(0, visible);
        if (generate) {
          MetaInfo meta;
          if (final) {
            meta = choice_meta_info(request, *final, detokenizer);
          } else {
            meta.id = request.request_id;
            meta.prompt_tokens = prompt_tokens;
            meta.completion_tokens = tokens_seen;
            meta.dp_rank = event->dp_rank;
            meta.cached_tokens = event->cached_tokens;
            meta.cached_tokens_device = event->cached_tokens_device;
            meta.cached_tokens_host = event->cached_tokens_host;
            meta.cached_tokens_storage = event->cached_tokens_storage;
            meta.storage_backend = event->storage_backend;
            meta.retraction_count = event->retraction_count;
            meta.reasoning_tokens =
                reasoning_token_count(emitted_ids, request.think_end_ids);
            meta.logprob_members = generate_logprob_members(
                request, event->input_logprobs, event->accumulated_logprobs,
                detokenizer);
          }
          if (first_chunk)
            meta.response_sent_to_client_ts = unix_seconds_realtime();
          write_sse(client, generate_chunk_json(
                                final ? final->result.text : emitted_text,
                                final ? final->result.output_token_ids
                                      : emitted_ids,
                                meta));
        } else if (responses) {
          responses_stream->step(output_parser, delta, emitted_ids,
                                 final ? &*final : nullptr);
        } else if (chat) {
          if (request.stream_continuous_usage)
            output_parser.usage = continuous_usage_json(prompt_tokens, tokens_seen,
                event->cached_tokens,
                reasoning_token_count(emitted_ids, request.think_end_ids));
          if (first_chunk) {
            ChatSseChunk role;
            role.role = "assistant";
            role.content = "";
            write_sse(client, chat_sse_chunk_json(request, model, created, role));
          }
          std::string logprobs;
          if (request.return_logprobs && !event->output_logprobs.empty())
            logprobs = chat_logprobs_json(event->output_logprobs, detokenizer);
          write_chat_stream_step(client, request, model, created, 0, output_parser,
                                 delta, emitted_ids, final ? &*final : nullptr,
                                 std::move(logprobs));
        } else {
          std::string logprobs;
          if (request.return_logprobs && !event->output_logprobs.empty())
            logprobs =
                completion_logprobs_json(event->output_logprobs, detokenizer);
          if (first_chunk && request.echo)
            delta = (request.prompt_text.empty()
                         ? detokenizer.decode(request.prompt_token_ids,
                                              request.skip_special_tokens)
                         : request.prompt_text) + delta;
          write_sse(client, completion_chunk_json(
                                request, model, created, 0, delta, logprobs,
                                final ? &final->finish : nullptr,
                                request.stream_continuous_usage
                                    ? continuous_usage_json(prompt_tokens, tokens_seen, std::nullopt,
                                        reasoning_token_count(emitted_ids, request.think_end_ids))
                                    : std::string()));
        }
        first_chunk = false;
      }
      if (terminal_received)
        break;
    }
    router.unregister_request(request.request_id);
    metrics.prompt_tokens.fetch_add(final->result.prompt_token_ids.size(),
                                    std::memory_order_relaxed);
    metrics.completion_tokens.fetch_add(final->completion_tokens,
                                        std::memory_order_relaxed);
    record_speculative_metrics(metrics, final->result);
    if (responses_stream) {
      responses_stream->finish(*final);
    } else if (responses) {
      write_response(client, {200, "OK",
                              responses_response_json(*final, request, created,
                                                      detokenizer)});
    } else if (request.stream) {
      if (chat)
        write_sse(client, chat_finish_chunk_json(request, model, created, 0,
                                                 final->finish,
                                                 output_parser.has_tool_calls()));
      // OMP's normal OpenAI stream does not request include_usage, but still
      // consumes a terminal usage chunk when present. Publish confirmed cache
      // hits so its persisted /stats data can account radix-prefix reuse.
      if (request.stream_include_usage ||
          (enable_cache_report && final->cached_tokens > 0))
        write_sse(client,
                  chat ? chat_usage_chunk_json(request, model, created, prompt_tokens,
                                               final->completion_tokens,
                                               final->cached_tokens,
                                               final->reasoning_tokens)
                       : completion_usage_chunk_json(
                             request, model, created, prompt_tokens,
                             final->completion_tokens,
                             final->cached_tokens,
                             final->reasoning_tokens));
      finish_sse(client);
    } else if (generate) {
      write_response(client, {200, "OK",
                              generate_response_json(*final, request,
                                                     detokenizer)});
    } else {
      std::vector<ChoiceOutput> choices;
      choices.push_back(std::move(*final));
      write_response(client, {200, "OK",
                              openai_response_json(choices, model, request,
                                                   detokenizer)});
    }
  } catch (...) {
    // An error raised while a Responses stream is open ends it with
    // response.failed (the client may already be gone).
    if (responses_stream && !responses_stream->terminated()) {
      try {
        try {
          throw;
        } catch (const std::exception &error) {
          responses_stream->fail(error.what());
        } catch (...) {
          responses_stream->fail("Internal server error");
        }
      } catch (...) {
      }
    }
    if (submitted && !terminal_received) {
      (void)runtime.cancel(request.request_id);
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (std::chrono::steady_clock::now() < deadline) {
        auto event = channel->wait(std::chrono::milliseconds(50));
        if (event && event->finish_reason) {
          terminal_received = true;
          break;
        }
      }
    }
    if (terminal_received && !result_collected) {
      try {
        (void)runtime.wait(request.request_id);
      } catch (...) {
      }
    }
    router.unregister_request(request.request_id);
    throw;
  }
}

void serve_multiple_generation(
    int client, GenerationRequest request, std::string_view model,
    qvac_grid::GenerationRuntime &runtime, RuntimeEventRouter &router,
    qvac_grid::NativeDetokenizerManager &detokenizer, HttpMetrics &metrics,
    const ServerArgs &options) {
  const bool scheduler_stops = runtime.evaluates_stop_strings();
  struct Candidate {
    std::string id;
    std::shared_ptr<RequestEventChannel> channel;
    std::string complete_text;
    std::string emitted_text;
    std::string stop_trimmed_text;
    std::vector<std::uint32_t> emitted_ids;
    bool submitted = false;
    bool terminal = false;
    bool result_collected = false;
    bool matched_stop = false;
    bool first_chunk = true;
    std::size_t stop_position = 0;
    std::size_t stop_token_count = 0;
    std::size_t tokens_seen = 0;
    std::optional<std::string> matched_stop_string;
    ChatStreamOutput output_parser;
    std::optional<ChoiceOutput> final;
  };
  // Candidates in expansion order: each prompt of a /generate batch (or the
  // single prompt), candidate_count samples each.
  const bool generate = request.endpoint == EndpointKind::Generate;
  const std::vector<GenerationRequest> bases =
      request.batch_items.empty() ? std::vector<GenerationRequest>{request}
                                  : request.batch_items;
  std::vector<GenerationRequest> items;
  for (const auto &base : bases)
    for (std::uint32_t sample = 0; sample < request.candidate_count; ++sample) {
      GenerationRequest item = base;
      item.batch_items.clear();
      if (!generate)
        item.request_id =
            request.request_id + "-choice-" + std::to_string(items.size());
      else if (request.candidate_count > 1)
        item.request_id = uuid4_hex();  // regenerate_rid()
      items.push_back(std::move(item));
    }
  std::vector<Candidate> candidates(items.size());
  const auto batch_signal = std::make_shared<qvac_grid::HttpEventSignal>();
  std::size_t remaining = candidates.size();
  const bool chat = request.endpoint == EndpointKind::ChatCompletion;
  const std::int64_t created = unix_seconds();
  const std::size_t prompt_tokens = request.prompt_token_ids.size();
  // The finish chunks follow the loop, in the order the choices completed.
  std::vector<std::size_t> completion_order;
  try {
    for (std::size_t index = 0; index < candidates.size(); ++index) {
      Candidate &candidate = candidates[index];
      candidate.id = items[index].request_id;
      candidate.channel = router.register_request(candidate.id, batch_signal);
      if (request.stream && chat)
        candidate.output_parser = make_chat_stream_output(request);
    }
    const auto prepare_candidate = [&](std::size_t index) {
      Candidate &candidate = candidates.at(index);
      const GenerationRequest &item = items[index];
      qvac_grid::GenerationRequest work;
      work.request_id = candidate.id;
      work.prompt_token_ids = item.prompt_token_ids;
      work.mm_inputs = item.mm_inputs;
      work.max_new_tokens = item.max_new_tokens;
      // n>1 expands into identical sampling params per choice (including
      // sampling_seed); the RNG streams still differ per row.
      work.sampling = item.sampling;
      work.priority = item.priority;
      work.routed_dp_rank = item.routed_dp_rank;
      work.cacheable = item.cacheable;
      work.stream = true;
      work.logprob_start_len = item.logprob_start_len;
      return work;
    };
    // Parallel sampling first caches each prompt with a prefill-only copy
    // (max_new_tokens=0) and waits for it, so the samples share its prefix.
    if (request.candidate_count > 1 && runtime.supports_prefill_only())
      for (const auto &base : bases) {
        qvac_grid::GenerationRequest warm;
        warm.request_id = uuid4_hex();
        warm.prompt_token_ids = base.prompt_token_ids;
        warm.mm_inputs = base.mm_inputs;
        warm.max_new_tokens = 0;
        warm.sampling = base.sampling;
        warm.priority = base.priority;
        warm.routed_dp_rank = base.routed_dp_rank;
        warm.cacheable = base.cacheable;
        warm.logprob_start_len = base.logprob_start_len;
        const auto channel = router.register_request(warm.request_id);
        intake_wait();
        (void)runtime.submit_token_ids(warm);
        intake_release();
        while (true) {
          const auto event = channel->wait(std::chrono::milliseconds(25));
          if (event && event->finish_reason)
            break;
        }
        (void)runtime.wait(warm.request_id);
        router.unregister_request(warm.request_id);
      }
    // Submit every choice together so the scheduler can continuously batch
    // their packed decode rows. Each choice has an independent
    // request/KV/recurrent-state slot.
    std::vector<qvac_grid::GenerationRequest> work;
    work.reserve(candidates.size());
    for (std::size_t index = 0; index < candidates.size(); ++index)
      work.push_back(prepare_candidate(index));
    intake_wait();
    (void)runtime.submit_token_ids_batch(std::move(work));
    intake_release();
    for (auto& candidate : candidates) candidate.submitted = true;
    const auto usage_chunk = [&] {
      std::size_t completion_tokens = 0;
      std::size_t reasoning_tokens = 0;
      std::size_t cached_tokens = 0;
      for (const auto &candidate : candidates) {
        completion_tokens += candidate.final ? candidate.final->completion_tokens
                                             : candidate.tokens_seen;
        reasoning_tokens +=
            candidate.final
                ? candidate.final->reasoning_tokens
                : reasoning_token_count(candidate.emitted_ids,
                                        request.think_end_ids);
        if (candidate.final)
          cached_tokens =
              std::max(cached_tokens, candidate.final->cached_tokens);
      }
      return chat ? chat_usage_chunk_json(request, model, created, prompt_tokens,
                                          completion_tokens, cached_tokens,
                                          reasoning_tokens)
                  : completion_usage_chunk_json(request, model, created,
                                                prompt_tokens,
                                                completion_tokens,
                                                cached_tokens,
                                                reasoning_tokens);
    };
    const auto fail = [&](int status, std::string message) {
      std::vector<std::string> payloads;
      if (request.stream) {
        payloads.push_back(
            streaming_error_json(status, message, http_status_name(status)));
        if (request.stream_include_usage)
          payloads.push_back(usage_chunk());
      }
      fail_generation_request(client, request.stream, status,
                              std::move(message), payloads);
    };
    auto last_runtime_event = std::chrono::steady_clock::now();
    if (request.stream)
      write_sse_header(client);
    while (remaining != 0) {
      const auto observed = batch_signal->snapshot();
      if (client_disconnected(client)) {
        for (auto &candidate : candidates)
          if (candidate.submitted && !candidate.terminal)
            (void)runtime.cancel(candidate.id);
        throw std::runtime_error("HTTP client disconnected");
      }
      bool progressed = false;
      for (std::size_t index = 0; index < candidates.size(); ++index) {
        Candidate &candidate = candidates[index];
        if (candidate.terminal)
          continue;
        const GenerationRequest &item = items[index];
        auto event = candidate.channel->wait(std::chrono::milliseconds(0));
        if (!event)
          continue;
        progressed = true;
        last_runtime_event = std::chrono::steady_clock::now();
        const bool terminal = event->finish_reason.has_value();
        if (terminal && !candidate.matched_stop) {
          if (const auto status = terminal_error_status(*event->finish_reason)) {
            candidate.terminal = true;
            --remaining;
            fail(*status, event->finish_reason->message.empty()
                              ? "Generation failed."
                              : event->finish_reason->message);
          }
        }
        candidate.complete_text = detokenizer.decode(
            stream_visible_output_token_ids(
                event->accumulated_token_ids, event->finish_reason,
                item.no_stop_trim, item.sampling.stop_token_ids,
                detokenizer),
            item.skip_special_tokens);
        if (!candidate.matched_stop) {
          if (const auto stop = text_stop(candidate.complete_text, item,
                                          event->finish_reason, scheduler_stops)) {
            candidate.matched_stop = true;
            candidate.stop_position = stop->visible_end;
            candidate.matched_stop_string = stop->matched;
            candidate.stop_trimmed_text =
                candidate.complete_text.substr(0, candidate.stop_position);
            candidate.stop_token_count = event->accumulated_token_ids.size();
            if (!terminal)
              (void)runtime.cancel(candidate.id);
          }
        }
        candidate.tokens_seen =
            candidate.matched_stop
                ? std::min(candidate.stop_token_count,
                           event->accumulated_token_ids.size())
                : event->accumulated_token_ids.size();
        candidate.emitted_ids.assign(
            event->accumulated_token_ids.begin(),
            event->accumulated_token_ids.begin() +
                static_cast<std::ptrdiff_t>(candidate.tokens_seen));
        if (terminal) {
          candidate.final = finalize_choice(
              runtime.wait(candidate.id), item, detokenizer,
              candidate.matched_stop_string, candidate.stop_token_count,
              candidate.stop_trimmed_text);
          candidate.result_collected = true;
          completion_order.push_back(index);
        }
        if (request.stream) {
          const std::size_t candidate_visible =
              candidate.matched_stop ? candidate.stop_position
              : terminal
                  ? candidate.complete_text.size()
                  : safe_stream_prefix(candidate.complete_text,
                                       item.sampling.stop_strs);
          const std::size_t visible = complete_utf8_prefix(
              std::string_view(candidate.complete_text)
                  .substr(0, candidate_visible));
          std::string delta;
          if (visible > candidate.emitted_text.size())
            delta = candidate.complete_text.substr(
                candidate.emitted_text.size(),
                visible - candidate.emitted_text.size());
          candidate.emitted_text = candidate.complete_text.substr(0, visible);
          if (generate) {
            // Each output dict gains its index.
            MetaInfo meta;
            if (candidate.final) {
              meta = choice_meta_info(item, *candidate.final, detokenizer);
            } else {
              meta.id = item.request_id;
              meta.prompt_tokens = item.prompt_token_ids.size();
              meta.completion_tokens = candidate.tokens_seen;
              meta.dp_rank = event->dp_rank;
              meta.cached_tokens = event->cached_tokens;
              meta.cached_tokens_device = event->cached_tokens_device;
              meta.cached_tokens_host = event->cached_tokens_host;
              meta.cached_tokens_storage = event->cached_tokens_storage;
              meta.storage_backend = event->storage_backend;
              meta.retraction_count = event->retraction_count;
              meta.reasoning_tokens =
                  reasoning_token_count(candidate.emitted_ids, item.think_end_ids);
              meta.logprob_members = generate_logprob_members(
                  item, event->input_logprobs, event->accumulated_logprobs,
                  detokenizer);
            }
            if (candidate.first_chunk)
              meta.response_sent_to_client_ts = unix_seconds_realtime();
            std::string chunk = generate_chunk_json(
                candidate.final ? candidate.final->result.text
                                : candidate.emitted_text,
                candidate.final ? candidate.final->result.output_token_ids
                                : candidate.emitted_ids,
                meta);
            chunk.pop_back();
            write_sse(client, chunk + ",\"index\":" + std::to_string(index) + "}");
          } else if (chat) {
            if (request.stream_continuous_usage)
              candidate.output_parser.usage = continuous_usage_json(item.prompt_token_ids.size(),
                  candidate.tokens_seen, event->cached_tokens,
                  reasoning_token_count(candidate.emitted_ids, item.think_end_ids));
            if (candidate.first_chunk) {
              ChatSseChunk role;
              role.index = index;
              role.role = "assistant";
              role.content = "";
              write_sse(client, chat_sse_chunk_json(request, model, created, role));
            }
            std::string logprobs;
            if (item.return_logprobs && !event->output_logprobs.empty())
              logprobs =
                  chat_logprobs_json(event->output_logprobs, detokenizer);
            write_chat_stream_step(
                client, request, model, created, index, candidate.output_parser,
                delta, candidate.emitted_ids,
                candidate.final ? &*candidate.final : nullptr,
                std::move(logprobs));
          } else {
            std::string logprobs;
            if (item.return_logprobs && !event->output_logprobs.empty())
              logprobs = completion_logprobs_json(event->output_logprobs,
                                                  detokenizer);
            write_sse(client,
                      completion_chunk_json(
                          request, model, created, index, delta, logprobs,
                          candidate.final ? &candidate.final->finish
                                          : nullptr,
                          request.stream_continuous_usage
                              ? continuous_usage_json(item.prompt_token_ids.size(), candidate.tokens_seen, std::nullopt,
                                  reasoning_token_count(candidate.emitted_ids, item.think_end_ids))
                              : std::string()));
          }
          candidate.first_chunk = false;
        }
        if (terminal) {
          candidate.terminal = true;
          --remaining;
        }
      }
      if (!progressed) {
        if (options.stream_idle_timeout_seconds > 0.0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          last_runtime_event)
                    .count() >= options.stream_idle_timeout_seconds) {
          for (auto &candidate : candidates)
            if (candidate.submitted && !candidate.terminal)
              (void)runtime.cancel(candidate.id);
          fail(503, "Request stream idle timeout reached.");
        }
        (void)batch_signal->wait(observed, std::chrono::milliseconds(25));
      }
    }

    std::vector<ChoiceOutput> choices;
    choices.reserve(candidates.size());
    for (auto &candidate : candidates) {
      router.unregister_request(candidate.id);
      choices.push_back(std::move(*candidate.final));
    }
    for (const auto &base : bases)
      metrics.prompt_tokens.fetch_add(base.prompt_token_ids.size(),
                                      std::memory_order_relaxed);
    for (const auto &choice : choices) {
      metrics.completion_tokens.fetch_add(choice.completion_tokens,
                                          std::memory_order_relaxed);
      record_speculative_metrics(metrics, choice.result);
    }
    if (request.stream && generate) {
      finish_sse(client);
    } else if (generate) {
      std::string body = "[";
      for (std::size_t index = 0; index < choices.size(); ++index)
        body += (index ? "," : "") +
                generate_response_json(choices[index], items[index], detokenizer);
      write_response(client, {200, "OK", body + "]"});
    } else if (request.stream) {
      if (chat)
        for (const std::size_t index : completion_order)
          write_sse(client,
                    chat_finish_chunk_json(
                        request, model, created, index, choices[index].finish,
                        candidates[index].output_parser.has_tool_calls()));
      const bool has_cached_choice =
          std::any_of(choices.begin(), choices.end(),
                      [](const ChoiceOutput &choice) {
                        return choice.cached_tokens > 0;
                      });
      if (request.stream_include_usage ||
          (enable_cache_report && has_cached_choice)) {
        std::size_t completion_tokens = 0;
        std::size_t reasoning_tokens = 0;
        std::size_t cached_tokens = 0;
        for (const auto &choice : choices) {
          completion_tokens += choice.completion_tokens;
          reasoning_tokens += choice.reasoning_tokens;
          cached_tokens = std::max(cached_tokens, choice.cached_tokens);
        }
        write_sse(client,
                  chat ? chat_usage_chunk_json(request, model, created, prompt_tokens,
                                               completion_tokens,
                                               cached_tokens,
                                               reasoning_tokens)
                       : completion_usage_chunk_json(
                             request, model, created, prompt_tokens,
                             completion_tokens, cached_tokens,
                             reasoning_tokens));
      }
      finish_sse(client);
    } else {
      write_response(client,
                     {200, "OK",
                      openai_response_json(choices, model, request, detokenizer)});
    }
  } catch (...) {
    const auto cleanup_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    for (auto &candidate : candidates) {
      if (candidate.submitted && !candidate.terminal)
        (void)runtime.cancel(candidate.id);
      while (candidate.submitted && !candidate.terminal && candidate.channel &&
             std::chrono::steady_clock::now() < cleanup_deadline) {
        auto event = candidate.channel->wait(std::chrono::milliseconds(25));
        if (event && event->finish_reason)
          candidate.terminal = true;
      }
      if (candidate.submitted && candidate.terminal &&
          !candidate.result_collected) {
        try {
          (void)runtime.wait(candidate.id);
        } catch (...) {
        }
      }
      if (candidate.channel)
        router.unregister_request(candidate.id);
    }
    throw;
  }
}

} // namespace qvac_grid::http
