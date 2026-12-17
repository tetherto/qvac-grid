#include "protocol.h"
#include "qvac_grid/multimodal/multimodal.h"

namespace qvac_grid::http {

void convert_chat_request(const Request &request,
                          const qvac_grid::json::Value::Object &root,
                          qvac_grid::NativeTokenizerManager &tokenizer,
                          const qvac_grid::ServingModelAdapter &serving_adapter,
                          const qvac_grid::ChatParsers &parsers,
                          std::uint32_t context_length, std::int64_t vocab_size,
                          const RequestCapabilities &capabilities,
                          GenerationRequest &result) {
    result.endpoint = EndpointKind::ChatCompletion;
    if (root.at("messages").array().empty())
      throw std::invalid_argument("Messages cannot be empty.");
    if (capabilities.tokenize_only) {
      if (const auto* kwargs = optional(root, "chat_template_kwargs"); kwargs && !kwargs->is_null() &&
          optional(kwargs->object(), "chat_template"))
        throw std::invalid_argument(
            "Request-supplied chat_template is not allowed. Start the server "
            "with --trust-request-chat-template to permit it.");
    }
    if (const auto *tools = optional(root, "tools");
        tools != nullptr && !tools->is_null())
      result.tools = parse_function_tools(*tools, request.body);

    result.parallel_tool_calls =
        optional_bool(root, "parallel_tool_calls", true);
    if (const auto *choice = optional(root, "tool_choice");
        choice != nullptr && !choice->is_null()) {
      if (!choice->is_string())
      {
        const auto &named = choice->object();
        if (const auto *type = optional(named, "type");
            type != nullptr && type->string() != "function")
          throw std::invalid_argument("only named function tool_choice is supported");
        result.tool_choice = GenerationRequest::ToolChoice::Named;
        result.named_tool = named.at("function").at("name").string();
      } else if (choice->string() == "none") {
        result.tool_choice = GenerationRequest::ToolChoice::None;
        result.tools.clear();
      } else if (choice->string() == "required")
        result.tool_choice = GenerationRequest::ToolChoice::Required;
      else if (choice->string() != "auto")
        throw std::invalid_argument(
            "tool_choice must be auto, none, required, or a named function");
    }
    // serving_chat._validate_request.
    if (result.tool_choice == GenerationRequest::ToolChoice::Required &&
        result.tools.empty())
      throw std::invalid_argument(
          "Tools cannot be empty if tool choice is set to required.");
    if (result.tool_choice == GenerationRequest::ToolChoice::Named &&
        result.tools.empty())
      throw std::invalid_argument(
          "Tools cannot be empty if tool choice is set to a specific tool.");
    if (result.tool_choice == GenerationRequest::ToolChoice::Named &&
        std::none_of(result.tools.begin(), result.tools.end(),
                     [&](const auto &tool) { return tool.name == result.named_tool; }))
      throw std::invalid_argument("Tool '" + result.named_tool +
                                  "' not found in tools list.");
    // A named call renders only the named tool into the template.
    auto render_tools = result.tools;
    if (result.tool_choice == GenerationRequest::ToolChoice::Named)
      std::erase_if(render_tools, [&](const auto &tool) { return tool.name != result.named_tool; });
    qvac_grid::ChatTemplateOptions options;
    std::vector<qvac_grid::ChatMessage> messages;
    std::string task;
    if (const auto *value = optional(root, "task");
        value != nullptr && !value->is_null()) {
      task = value->string();
      static constexpr std::string_view kTasks[] = {
          "action", "query", "authority", "domain", "title", "read_url"};
      if (std::find(std::begin(kTasks), std::end(kTasks), task) ==
          std::end(kTasks))
        throw std::invalid_argument(
            "task must be action, query, authority, domain, title, or "
            "read_url");
    }
    qvac_grid::ChatRequestView chat_request;
    chat_request.root = &root;
    chat_request.raw_body = request.body;
    chat_request.tools = render_tools;
    chat_request.task = task;
    chat_request.tokenizer = &tokenizer.tokenizer();
    chat_request.reasoning_parser = parsers.reasoning_parser;
    chat_request.tool_call_parser = parsers.tool_call_parser;
    // Media admission is shared even when the model owns chat tokenization.
    // The custom hook's encoded IDs still go through the normal MM processor.
    qvac_grid::validate_chat_media_content(root.at("messages"),
        capabilities.is_multimodal.value_or(capabilities.mm_processor ||
                                            !serving_adapter.image_placeholder().empty()));
    result.image_data = collect_chat_media(root.at("messages"));
    if (!result.image_data.empty() && !capabilities.tokenize_only) {
      if (capabilities.image_speculation && capabilities.image_speculative_mode!=qvac_grid::ImageSpeculativeMode::PrefillOnly)
        throw std::invalid_argument("image inputs with NEXTN/EAGLE are unsupported");
      if (!capabilities.mm_processor)
        throw std::invalid_argument("selected model/configuration has no qualified image serving path");
    }
    std::optional<std::vector<std::uint32_t>> encoded_prompt;
    if (auto processed = serving_adapter.process_chat_request(chat_request)) {
      if (capabilities.tokenize_only && optional(root, "add_generation_prompt") &&
          !root.at("add_generation_prompt").is_null())
        throw std::invalid_argument(
            "add_generation_prompt is supported only with a Jinja chat template.");
      messages = std::move(processed->messages);
      options = std::move(processed->options);
      result.assistant_prefix = std::move(processed->assistant_prefix);
      result.reasoning_effort = std::move(processed->reasoning_effort);
      result.sampling.require_reasoning = processed->require_reasoning;
      result.force_reasoning = processed->force_reasoning;
      encoded_prompt = std::move(processed->prompt_token_ids);
      if (encoded_prompt) result.prompt_text = std::move(processed->prompt_text);
      result.output_parser = std::move(processed->output_parser);
    } else {
      bool has_image = false;
      messages = parse_chat_messages(root.at("messages"), has_image, capabilities.tokenize_only,serving_adapter.image_placeholder(),serving_adapter.video_placeholder());
      const auto *effort = optional(root, "reasoning_effort");
      options.enable_thinking = optional_bool(root, "enable_thinking", true);
      options.preserve_thinking = optional_bool(root, "preserve_thinking", true);
      if (effort != nullptr && !effort->is_null() && effort->is_string())
        options.reasoning_effort = effort->string();
      if (const auto *kwargs = optional(root, "chat_template_kwargs"); kwargs && !kwargs->is_null()) {
        const auto &values = kwargs->object();
        // Preserve arbitrary template values; only literal False disables
        // the reasoning toggle. Rendering receives the original JSON.
        for (const auto key : {"enable_thinking", "thinking"})
          if (const auto* flag = optional(values, key))
            options.enable_thinking = !(flag->is_boolean() && !flag->boolean());
        if (const auto* flag = optional(values, "preserve_thinking"))
          options.preserve_thinking = !(flag->is_boolean() && !flag->boolean());
        if (const auto *v = optional(values, "reasoning_effort"); v && v->is_string())
          options.reasoning_effort = v->string();
      }
      options.tools = render_tools;
      options.request_json = request.body;
      options.tokenize_only = capabilities.tokenize_only;
      {
        const bool continuation = optional_bool(root, "continue_final_message", false);
        if (const auto* format = optional(root, "add_generation_prompt");
            format && !format->is_null()) {
          options.add_generation_prompt = format->boolean();
          if (continuation && !options.add_generation_prompt)
            throw std::invalid_argument(
                "continue_final_message needs add_generation_prompt to open the assistant turn.");
        }
        if ((!optional(root, "add_generation_prompt") || root.at("add_generation_prompt").is_null() || continuation) &&
            !messages.empty() && messages.back().role == "assistant" &&
            root.at("messages").array().back().at("content").is_string()) {
          if (continuation) {
            result.assistant_prefix = messages.back().content;
            messages.pop_back();
            options.remove_final_message = true;
          } else {
            options.convert_final_message_to_user = true;
            messages.back().role = "user";
            messages.back().reasoning_content.clear();
            messages.back().tool_calls.clear();
          }
        }
      }
      // The chat templates on this path pre-fill the opening <think> marker
      // when thinking is enabled, so the reasoning parser is constructed with
      // force_reasoning=True; the request then requires reasoning.
      result.force_reasoning = options.enable_thinking;
      result.sampling.require_reasoning = options.enable_thinking;
    }
    result.separate_reasoning = optional_bool(root, "separate_reasoning", true);
    result.stream_reasoning = optional_bool(root, "stream_reasoning", true);
    if (const auto *kwargs = optional(root, "chat_template_kwargs");
        kwargs != nullptr && kwargs->is_object()) {
      // Only an exact boolean `true` enables force_nonempty_content.
      const auto *flag = optional(kwargs->object(), "force_nonempty_content");
      result.force_nonempty_content =
          flag != nullptr && flag->is_boolean() && flag->boolean();
    }
    // reasoning_tokens are counted only for require_reasoning (thinking-mode)
    // requests, against the reasoning parser's encoded think_end_token.
    if (result.force_reasoning && !parsers.reasoning_parser.empty())
      if (const auto detector =
              qvac_grid::make_reasoning_detector(parsers.reasoning_parser, false, false))
        result.think_end_ids = tokenizer.encode(detector->think_end_token());
    // Active tools with tool_choice != none keep special tokens in the
    // decoded text for the DSML parser.
    result.skip_special_tokens = optional_bool(root, "skip_special_tokens", true);
    if (!result.tools.empty() &&
        result.tool_choice != GenerationRequest::ToolChoice::None)
      result.skip_special_tokens = false;
    result.parsers = parsers;
    if (parsers.tool_call_parser.empty() &&
        result.tool_choice != GenerationRequest::ToolChoice::Required &&
        result.tool_choice != GenerationRequest::ToolChoice::Named)
      result.tools.clear();
    if (parsers.reasoning_parser.empty()) {
      result.separate_reasoning = false;
      result.force_reasoning = false;
      // Without a reasoning parser no request requires reasoning.
      result.sampling.require_reasoning = false;
      result.think_end_ids.clear();
    }
    result.prompt_thinking = options.enable_thinking;
    if (!encoded_prompt)
      result.prompt_text = serving_adapter.render_chat(messages, options);
    if (const auto *input_ids = optional(root, "input_ids");
        input_ids != nullptr && !input_ids->is_null())
      result.prompt_token_ids = parse_token_ids(*input_ids, "input_ids");
    else if (encoded_prompt)
      result.prompt_token_ids = std::move(*encoded_prompt);
    else
      result.prompt_token_ids = tokenizer.encode(result.prompt_text);
    if (!result.assistant_prefix.empty()) {
      // Append the assistant prefix's token ids, without a leading BOS.
      std::vector<std::uint32_t> encoded =
          tokenizer.encode(result.assistant_prefix);
      const std::vector<std::uint32_t> bos =
          tokenizer.encode("<｜begin▁of▁sentence｜>");
      if (!encoded.empty() && bos.size() == 1 && encoded.front() == bos.front())
        encoded.erase(encoded.begin());
      result.prompt_token_ids.insert(result.prompt_token_ids.end(),
                                     encoded.begin(), encoded.end());
    }
    if (capabilities.tokenize_only) {
      if (!encoded_prompt && optional(root, "add_generation_prompt") &&
          !root.at("add_generation_prompt").is_null() &&
          optional_bool(root, "add_special_tokens", false))
        result.prompt_token_ids = tokenizer.tokenizer().encode(result.prompt_text, true);
      return;
    }
    // The effective max_tokens preserves an explicitly supplied zero.
    result.requested_max_new_tokens = chat_output_limit(root);
    // serving_chat._validate_request.
    if (result.requested_max_new_tokens &&
        *result.requested_max_new_tokens > context_length)
      throw std::invalid_argument(
          "max_completion_tokens is too large: " +
          std::to_string(*result.requested_max_new_tokens) +
          ".This model supports at most " + std::to_string(context_length) +
          " completion tokens.");
    // generation_config.json defaults only apply to chat.
    // --sampling-defaults openai keeps OpenAI defaults for chat too.
    result.sampling.defaults_source = capabilities.model_sampling_defaults
                                          ? qvac_grid::SamplingDefaultsSource::Model
                                          : qvac_grid::SamplingDefaultsSource::OpenAI;
    parse_sampling(root, result, vocab_size);
    // logprobs is a bool; top_logprobs only counts when logprobs=true (and
    // defaults to 0).
    result.return_logprobs = optional_bool(root, "logprobs", false);
    if (const auto *v = optional(root, "top_logprobs"); v != nullptr &&
                                                        !v->is_null())
      result.top_logprobs = parse_top_logprobs(*v, "top_logprobs", vocab_size);
    if (!result.return_logprobs)
      result.top_logprobs = 0;
}



std::string parse_chat_content(const qvac_grid::json::Value &content, bool system,
                               bool &has_image, std::string_view image_placeholder, std::string_view video_placeholder) {
  if (content.is_null())
    return {};
  if (content.is_string())
    return content.string();
  std::string result;
  for (const auto &part_value : content.array()) {
    if (part_value.is_string()) {
      result += part_value.string();
      continue;
    }
    const auto &part = part_value.object();
    const auto *type_value = optional(part, "type");
    const std::string type = type_value == nullptr ? "" : type_value->string();
    if (type == "text" || type == "input_text" ||
        (type.empty() && optional(part, "text") != nullptr)) {
      result += part.at("text").string();
    } else if (type == "image_url" || type == "input_image" || type == "image" ||
             optional(part, "image_url") || optional(part, "image")) {
      if (system)
        throw std::invalid_argument("system message cannot contain images");
      has_image = true;
      if (image_placeholder.empty()) throw std::invalid_argument("selected model has no image chat placeholder hook");
      result += image_placeholder;
    } else if (type == "video_url") {
      if (video_placeholder.empty()) throw std::invalid_argument("selected model has no video chat placeholder hook");
      has_image = true;
      result += video_placeholder;
    } else if (type.find("audio") != std::string::npos ||
               optional(part, "audio") || optional(part, "input_audio"))
      throw std::invalid_argument("audio inputs are not supported");
    else if (type.find("video") != std::string::npos || optional(part, "video"))
      throw std::invalid_argument("video inputs are not supported");
    else
      throw std::invalid_argument("unsupported chat content part: " + type);
  }
  return result;
}
std::vector<qvac_grid::ChatMessage> parse_chat_messages(const qvac_grid::json::Value &value,
                                                  bool &has_image, bool tokenize_only, std::string_view image_placeholder, std::string_view video_placeholder) {
  std::vector<qvac_grid::ChatMessage> messages;
  for (const auto &item_value : value.array()) {
    const auto &item = item_value.object();
    qvac_grid::ChatMessage message;
    message.role = item.at("role").string();
    if (!tokenize_only && message.role == "developer")
      message.role = "system";
    else if (!tokenize_only && message.role == "function")
      message.role = "tool";
    if (!tokenize_only && message.role != "system" && message.role != "user" &&
        message.role != "assistant" && message.role != "tool")
      throw std::invalid_argument("unsupported chat message role: " +
                                  message.role);
    if (const auto *name = optional(item, "name"); name != nullptr &&
        (name->string().empty() || name->string().size() > 256))
      throw std::invalid_argument("chat message name is invalid");
    if (message.role == "tool") {
      const auto *tool_call_id = optional(item, "tool_call_id");
      if (tool_call_id == nullptr && item.at("role").string() != "function")
        throw std::invalid_argument("tool message requires tool_call_id");
      if (tool_call_id != nullptr &&
          (tool_call_id->string().empty() || tool_call_id->string().size() > 256))
        throw std::invalid_argument("tool_call_id is invalid");
    }
    if (const auto *content = optional(item, "content"))
      message.content =
          parse_chat_content(*content, message.role == "system", has_image,image_placeholder,video_placeholder);
    if (const auto *reasoning = optional(item, "reasoning_content");
        reasoning && !reasoning->is_null())
      message.reasoning_content = reasoning->string();
    if (const auto *tool_calls = optional(item, "tool_calls");
        tool_calls && !tool_calls->is_null()) {
      if (message.role != "assistant")
        throw std::invalid_argument(
            "tool_calls are only valid on assistant messages");
      message.tool_calls = parse_message_tool_calls(*tool_calls);
    }
    messages.push_back(std::move(message));
  }
  while (!tokenize_only && messages.size() > 1 &&
         messages[0].role == "system" &&
         messages[1].role == "system") {
    if (!messages[0].content.empty() && !messages[1].content.empty())
      messages[0].content.push_back('\n');
    messages[0].content += messages[1].content;
    messages.erase(messages.begin() + 1);
  }
  return messages;
}
// The tool call id for every parser except kimi_k2/k3:
// f"call_{uuid.uuid4().hex[:24]}".
std::string new_tool_call_id() { return "call_" + uuid4_hex().substr(0, 24); }

// protocol.ToolCall: index is the call ordinal, matching streaming deltas.
std::string tool_calls_json(const qvac_grid::ParsedAssistantOutput &parsed) {
  std::string output = "[";
  for (std::size_t index = 0; index < parsed.tool_calls.size(); ++index) {
    if (index)
      output.push_back(',');
    const auto &call = parsed.tool_calls[index];
    output += "{\"id\":" + quoted_json(new_tool_call_id()) +
              ",\"index\":" + std::to_string(index) +
              ",\"type\":\"function\",\"function\":{\"name\":" +
              quoted_json(call.name) +
              ",\"arguments\":" + quoted_json(call.arguments_json) + "}}";
  }
  return output + ']';
}
// The chat choice's logprobs object (ChoiceLogprobs).
std::string chat_logprobs_json(
    const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
    qvac_grid::NativeDetokenizerManager &detokenizer) {
  std::string output = "{\"content\":[";
  for (std::size_t index = 0; index < entries.size(); ++index) {
    if (index)
      output.push_back(',');
    const auto &entry = entries[index];
    const std::string token = detokenizer.decode({entry.token_id}, false);
    output += "{\"token\":" + quoted_json(token) +
              ",\"bytes\":" + bytes_json(token) +
              ",\"logprob\":" + number_json(entry.logprob) +
              ",\"top_logprobs\":[";
    for (std::size_t top = 0; top < entry.top_logprobs.size(); ++top) {
      if (top)
        output.push_back(',');
      const auto &[id, logprob] = entry.top_logprobs[top];
      const std::string top_token = detokenizer.decode({id}, false);
      output += "{\"token\":" + quoted_json(top_token) +
                ",\"bytes\":" + bytes_json(top_token) +
                ",\"logprob\":" + number_json(logprob) + '}';
    }
    output += "]}";
  }
  return output + "]}";
}

qvac_grid::ReasoningParseOptions reasoning_parse_options(
    const GenerationRequest &request) {
  qvac_grid::ReasoningParseOptions options;
  options.force_reasoning = request.force_reasoning;
  options.separate_reasoning = request.separate_reasoning;
  options.stream_reasoning = request.stream_reasoning;
  options.force_nonempty_content = request.force_nonempty_content;
  options.previous_content = request.assistant_prefix;
  return options;
}

// The chat message omits absent tool_calls.
std::string chat_message_json(const GenerationRequest &request,
                              const qvac_grid::ParsedAssistantOutput &parsed) {
  return "{\"role\":\"assistant\",\"content\":" + quoted_json(parsed.content) +
         ",\"reasoning_content\":" +
         (request.separate_reasoning && !parsed.reasoning_content.empty()
              ? quoted_json(parsed.reasoning_content) : "null") +
         (parsed.tool_calls.empty() ? ""
              : ",\"tool_calls\":" + tool_calls_json(parsed)) + "}";
}

// A ChatCompletionResponseChoice: null fields are kept; hidden_states,
// prompt_token_ids, response_token_ids and meta_info are omitted when unset.
// The engine finish handed to a token-id output parser.
qvac_grid::ChatOutputFinish chat_output_finish(const FinishInfo &finish) {
  qvac_grid::ChatOutputFinish out;
  out.type = finish.type == FinishInfo::Type::Stop     ? qvac_grid::ChatOutputFinish::Type::Stop
             : finish.type == FinishInfo::Type::Length ? qvac_grid::ChatOutputFinish::Type::Length
                                                       : qvac_grid::ChatOutputFinish::Type::Abort;
  out.matched_token = finish.matched_token_id;
  out.matched_string = finish.matched_string;
  return out;
}
// protocol.ToolCall for a streamed or whole call: id, index, type, function.
std::string chat_tool_call_json(const qvac_grid::ParsedToolCallDelta &call) {
  return "{\"id\":" +
         (call.name ? quoted_json(new_tool_call_id()) : std::string("null")) +
         ",\"index\":" + std::to_string(call.index) +
         ",\"type\":\"function\",\"function\":{\"name\":" +
         optional_string_json(call.name) +
         ",\"arguments\":" + quoted_json(call.arguments) + "}}";
}
// A whole choice through the token-id parser: whole_tool_calls joins each
// call's pieces, indexed in call order, and a natural stop becomes
// tool_calls.
std::string chat_token_choice_json(const ChoiceOutput &choice,
                                   const GenerationRequest &request,
                                   std::size_t index,
                                   qvac_grid::NativeDetokenizerManager &detokenizer) {
  const auto parser = request.output_parser();
  const qvac_grid::ChatOutputDelta delta =
      parser->finish(choice.result.output_token_ids, chat_output_finish(choice.finish),
                     request.no_stop_trim);
  std::map<std::size_t, qvac_grid::ParsedToolCallDelta> calls;
  for (const auto &piece : delta.tool_calls) {
    if (piece.name)
      calls[piece.index] = {piece.index, piece.name, piece.arguments};
    else
      calls.at(piece.index).arguments += piece.arguments;
  }
  std::string finish(finish_type_name(choice.finish.type));
  std::string matched_stop = matched_stop_json(choice.finish);
  // The chat message omits absent tool_calls.
  std::string tool_calls;
  if (!calls.empty()) {
    tool_calls = ",\"tool_calls\":[";
    for (const auto &[call_index, call] : calls)
      tool_calls += (tool_calls.back() == '[' ? "" : ",") + chat_tool_call_json(call);
    tool_calls += "]";
    if (choice.finish.type == FinishInfo::Type::Stop) {
      finish = "tool_calls";
      matched_stop = "null";
    }
  }
  return "{\"index\":" + std::to_string(index) +
         ",\"message\":{\"role\":\"assistant\",\"content\":" +
         quoted_json(delta.content) + ",\"reasoning_content\":" +
         (delta.reasoning.empty() ? "null" : quoted_json(delta.reasoning)) +
         tool_calls + "},\"logprobs\":" +
         (request.return_logprobs
              ? chat_logprobs_json(choice.result.output_logprobs, detokenizer)
              : "null") +
         ",\"finish_reason\":" + quoted_json(finish) +
         ",\"matched_stop\":" + matched_stop + "}";
}
std::string chat_choice_json(const ChoiceOutput &choice,
                             const GenerationRequest &request,
                             std::size_t index,
                             qvac_grid::NativeDetokenizerManager &detokenizer) {
  if (request.output_parser)
    return chat_token_choice_json(choice, request, index, detokenizer);
  const qvac_grid::ParsedAssistantOutput parsed =
      qvac_grid::parse_chat_output(choice.result.text, request.tools,
                                   reasoning_parse_options(request), request.parsers);
  std::string finish(finish_type_name(choice.finish.type));
  std::string matched_stop = matched_stop_json(choice.finish);
  // With tool calls, a natural stop becomes tool_calls with a null
  // matched_stop.
  if (!parsed.tool_calls.empty() && choice.finish.type == FinishInfo::Type::Stop) {
    finish = "tool_calls";
    matched_stop = "null";
  }
  return "{\"index\":" + std::to_string(index) +
         ",\"message\":" + chat_message_json(request, parsed) +
         ",\"logprobs\":" +
         (request.return_logprobs
              ? chat_logprobs_json(choice.result.output_logprobs, detokenizer)
              : "null") +
         ",\"finish_reason\":" + quoted_json(finish) +
         ",\"matched_stop\":" + matched_stop + "}";
}
std::string chat_sse_chunk_json(const GenerationRequest &request,
                                std::string_view model, std::int64_t created,
                                const ChatSseChunk &chunk) {
  std::string delta =
      "{\"reasoning_content\":" + optional_string_json(chunk.reasoning_content);
  if (chunk.role)
    delta += ",\"role\":" + quoted_json(*chunk.role);
  if (chunk.content)
    delta += ",\"content\":" + quoted_json(*chunk.content);
  delta += "}";
  return "{\"id\":" + quoted_json(request.request_id) +
         ",\"object\":\"chat.completion.chunk\",\"created\":" +
         std::to_string(created) + ",\"model\":" + quoted_json(model) +
         ",\"choices\":[{\"index\":" + std::to_string(chunk.index) +
         ",\"delta\":" + delta + ",\"logprobs\":" +
         (chunk.logprobs.empty() ? "null" : chunk.logprobs) +
         ",\"finish_reason\":" + optional_string_json(chunk.finish_reason) +
         ",\"matched_stop\":" + chunk.matched_stop + "}]" +
         (chunk.usage.empty() ? "" : ",\"usage\":" + chunk.usage) + "}";
}
// The finish chunk a chat stream emits per index after the output loop.
std::string chat_finish_chunk_json(const GenerationRequest &request,
                                   std::string_view model, std::int64_t created,
                                   std::size_t index,
                                   const FinishInfo &finish,
                                   bool has_tool_calls) {
  ChatSseChunk chunk;
  chunk.index = index;
  chunk.finish_reason = std::string(finish_type_name(finish.type));
  chunk.matched_stop = matched_stop_json(finish);
  if (has_tool_calls && finish.type == FinishInfo::Type::Stop)
    chunk.finish_reason = "tool_calls";
  return chat_sse_chunk_json(request, model, created, chunk);
}
// A streamed tool-call delta: the first chunk of a call carries the id and
// name, argument deltas carry null.
std::string stream_tool_call_json(const qvac_grid::ParsedToolCallDelta &call) {
  return chat_tool_call_json(call);
}
// A chat chunk in its full pydantic shape, used for content and tool-call
// chunks while tool parsing is active (absent tool_calls omitted, usage null).
std::string chat_pydantic_chunk_json(const GenerationRequest &request,
                                     std::string_view model, std::int64_t created,
                                   std::size_t index,
                                     const std::optional<std::string> &content,
                                     const std::string &tool_call_json,
                                     std::string_view usage) {
  return "{\"id\":" + quoted_json(request.request_id) +
         ",\"object\":\"chat.completion.chunk\",\"created\":" +
         std::to_string(created) + ",\"model\":" + quoted_json(model) +
         ",\"choices\":[{\"index\":" + std::to_string(index) +
         ",\"delta\":{\"role\":null,\"content\":" +
         optional_string_json(content) +
         ",\"reasoning_content\":null" +
         (tool_call_json.empty() ? "" : ",\"tool_calls\":[" + tool_call_json + "]") +
         "},\"logprobs\":null,\"finish_reason\":null,\"matched_stop\":null}]"
         ",\"usage\":" + (usage.empty() ? "null" : std::string(usage)) + "}";
}
// The stream_options.include_usage chunk (pydantic, choices empty).
std::string chat_usage_chunk_json(const GenerationRequest &request,
                                  std::string_view model, std::int64_t created,
                                  std::size_t prompt_tokens,
                                  std::size_t completion_tokens,
                                  std::size_t cached_tokens,
                                  std::size_t reasoning_tokens) {
  return "{\"id\":" + quoted_json(request.request_id) +
         ",\"object\":\"chat.completion.chunk\",\"created\":" +
         std::to_string(created) + ",\"model\":" + quoted_json(model) +
         ",\"choices\":[],\"usage\":" +
         usage_json(prompt_tokens, completion_tokens, cached_tokens,
                    reasoning_tokens, false) +
         "}";
}
ChatStreamOutput make_chat_stream_output(const GenerationRequest &request) {
  ChatStreamOutput output;
  if (request.output_parser)
    output.tokens = request.output_parser();
  else
    output.text = qvac_grid::make_chat_stream_parser(
        request.tools, reasoning_parse_options(request), request.parsers);
  return output;
}

// The SSE chunks of one engine chunk: a reasoning chunk, a content chunk,
// then one chunk per tool-call piece; the step's logprobs ride on the first.
void write_chat_token_stream_step(int client, const GenerationRequest &request,
                                  std::string_view model, std::int64_t created,
                                  std::size_t index,
                                  ChatStreamOutput &output,
                                  const std::vector<std::uint32_t> &emitted_ids,
                                  const ChoiceOutput *final, std::string logprobs) {
  const std::vector<std::uint32_t> &ids =
      final ? final->result.output_token_ids : emitted_ids;
  const std::size_t from = std::min(output.consumed_tokens, ids.size());
  const std::span<const std::uint32_t> new_ids(ids.data() + from, ids.size() - from);
  output.consumed_tokens = std::max(output.consumed_tokens, ids.size());
  const qvac_grid::ChatOutputDelta delta =
      final ? output.tokens->finish(new_ids, chat_output_finish(final->finish),
                                    request.no_stop_trim)
            : output.tokens->feed(new_ids);
  if (!delta.tool_calls.empty()) output.token_tool_calls = true;
  if (!delta.reasoning.empty()) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.usage = output.usage;
    chunk.reasoning_content = delta.reasoning;
    chunk.logprobs = std::move(logprobs);
    logprobs.clear();
    write_sse(client, chat_sse_chunk_json(request, model, created, chunk));
  }
  if (!delta.content.empty()) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.usage = output.usage;
    chunk.content = delta.content;
    chunk.logprobs = std::move(logprobs);
    logprobs.clear();
    write_sse(client, chat_sse_chunk_json(request, model, created, chunk));
  }
  for (const auto &piece : delta.tool_calls)
    write_sse(client, chat_pydantic_chunk_json(
                          request, model, created, index, std::nullopt,
                          chat_tool_call_json({piece.index, piece.name, piece.arguments}), output.usage));
  if (!logprobs.empty()) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.usage = output.usage;
    chunk.logprobs = std::move(logprobs);
    write_sse(client, chat_sse_chunk_json(request, model, created, chunk));
  }
}

void write_chat_stream_step(int client, const GenerationRequest &request,
                            std::string_view model, std::int64_t created,
                            std::size_t index, ChatStreamOutput &output,
                            const std::string &delta,
                            const std::vector<std::uint32_t> &emitted_ids,
                            const ChoiceOutput *final, std::string logprobs) {
  if (output.tokens) {
    write_chat_token_stream_step(client, request, model, created, index, output,
                                 emitted_ids, final, std::move(logprobs));
    return;
  }
  qvac_grid::ServingOutputStreamParser &parser = *output.text;
  const bool flush = final != nullptr && final->finish.type != FinishInfo::Type::Abort;
  qvac_grid::ParsedToolStreamDelta parsed = parser.parse(delta);
  if (flush) {
    qvac_grid::ParsedToolStreamDelta flushed = parser.finish();
    parsed.reasoning_content += flushed.reasoning_content;
    parsed.content += flushed.content;
    for (auto &call : flushed.tool_calls)
      parsed.tool_calls.push_back(std::move(call));
  }
  if (!parsed.reasoning_content.empty()) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.usage = output.usage;
    chunk.reasoning_content = parsed.reasoning_content;
    chunk.logprobs = std::move(logprobs);
    logprobs.clear();
    write_sse(client, chat_sse_chunk_json(request, model, created, chunk));
  }
  if (!request.tools.empty() && !request.parsers.tool_call_parser.empty()) {
    if (!parsed.content.empty())
      write_sse(client, chat_pydantic_chunk_json(request, model, created, index,
                                                 parsed.content, {}, output.usage));
    for (const auto &call : parsed.tool_calls)
      write_sse(client, chat_pydantic_chunk_json(request, model, created, index,
                                                 std::nullopt,
                                                 stream_tool_call_json(call), output.usage));
  } else if (!parsed.content.empty()) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.usage = output.usage;
    chunk.content = parsed.content;
    chunk.logprobs = std::move(logprobs);
    logprobs.clear();
    write_sse(client, chat_sse_chunk_json(request, model, created, chunk));
  }
  if (!logprobs.empty()) {
    ChatSseChunk chunk;
    chunk.index = index;
    chunk.usage = output.usage;
    chunk.logprobs = std::move(logprobs);
    write_sse(client, chat_sse_chunk_json(request, model, created, chunk));
  }
}

} // namespace qvac_grid::http
