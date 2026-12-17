// /v1/responses for non-harmony models. The request becomes a chat request,
// served by the chat path (serving_chat.cpp); this file validates the
// Responses request, builds that chat request, and turns the chat output into
// Responses output items, as one response or as typed SSE events.
//
// Not supported, and rejected because there is no response store: stored
// responses (previous_response_id, background, GET/cancel by id). Harmony
// (gpt-oss), built-in tools served by a tool server, the Beam tool adapter,
// Muse namespaces and response templates have no native model or server path.

#include "serving_responses.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <span>

#include "responses_adapters.h"

namespace qvac_grid::http {
namespace {

using responses::Ordered;

constexpr std::string_view kReasoningEffortTiers[] = {
    "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"};
// ECHOABLE_REASONING_EFFORTS: the tiers the response's `reasoning` echoes.
constexpr std::string_view kEchoableEfforts[] = {"minimal", "low", "medium", "high"};
constexpr std::string_view kToolTypes[] = {
    "function", "web_search", "web_search_preview", "code_interpreter",
    "file_search", "image_generation", "computer_use_preview", "local_shell",
    "shell", "mcp", "custom", "namespace", "tool_search"};
constexpr std::string_view kIncludeValues[] = {
    "code_interpreter_call.outputs", "computer_call_output.output.image_url",
    "file_search_call.results", "message.input_image.image_url",
    "message.output_text.logprobs", "reasoning.encrypted_content"};

template <std::size_t N>
bool one_of(std::string_view value, const std::string_view (&values)[N]) {
  return std::find(std::begin(values), std::end(values), value) != std::end(values);
}

std::string dump(const Ordered &value) {
  return value.dump(-1, ' ', false, Ordered::error_handler_t::replace);
}

// A request-model validation failure: HTTP 400 with type "Bad Request".
[[noreturn]] void validation_error(std::string message) {
  throw ResponsesHttpError(400, std::move(message), "Bad Request");
}
// An invalid-request error naming the offending parameter, if any.
[[noreturn]] void request_error(std::string message,
                                std::optional<std::string> param = std::nullopt,
                                int status = 400) {
  throw ResponsesHttpError(status, std::move(message), "invalid_request_error",
                           std::move(param));
}

const Ordered *member(const Ordered &object, std::string_view key) {
  const auto found = object.find(std::string(key));
  return found == object.end() ? nullptr : &*found;
}
// A present, non-null member.
const Ordered *present(const Ordered &object, std::string_view key) {
  const auto *value = member(object, key);
  return value && !value->is_null() ? value : nullptr;
}
std::string string_or(const Ordered &object, std::string_view key, std::string fallback = {}) {
  const auto *value = present(object, key);
  return value && value->is_string() ? value->get<std::string>() : fallback;
}
// Python truthiness of a JSON value.
bool truthy(const Ordered *value) {
  if (!value || value->is_null()) return false;
  if (value->is_boolean()) return value->get<bool>();
  if (value->is_string()) return !value->get_ref<const std::string &>().empty();
  if (value->is_number_integer()) return value->get<std::int64_t>() != 0;
  if (value->is_number()) return value->get<double>() != 0.0;
  return !value->empty();
}

void expect(bool condition, std::string_view field, std::string_view what) {
  if (!condition)
    validation_error(std::string(field) + ": Input should be " + std::string(what));
}
void expect_optional_string(const Ordered &object, std::string_view field) {
  if (const auto *value = present(object, field))
    expect(value->is_string(), field, "a valid string");
}
void expect_optional_bool(const Ordered &object, std::string_view field) {
  if (const auto *value = present(object, field))
    expect(value->is_boolean(), field, "a valid boolean");
}
void expect_optional_number(const Ordered &object, std::string_view field) {
  if (const auto *value = present(object, field))
    expect(value->is_number() && !value->is_boolean(), field, "a valid number");
}
void expect_optional_integer(const Ordered &object, std::string_view field) {
  if (const auto *value = present(object, field))
    expect(value->is_number_integer() ||
               (value->is_number_float() &&
                value->get<double>() == static_cast<double>(static_cast<std::int64_t>(value->get<double>()))),
           field, "a valid integer");
}

std::string number_echo(const Ordered &value) {
  // Optional[float] fields echo as floats (pydantic coerces 1 to 1.0).
  return dump(Ordered(value.get<double>()));
}

// Inline system-message support, probed once per serving adapter through its
// own chat renderer: true when a mid-conversation system message renders in
// place. A model with its own chat encoder (no Jinja template to render)
// answers false.
bool supports_inline_system(const qvac_grid::ServingModelAdapter &adapter) {
  static std::mutex mutex;
  static std::map<const void *, bool> cache;
  std::lock_guard lock(mutex);
  if (const auto found = cache.find(&adapter); found != cache.end()) return found->second;
  constexpr std::string_view kSentinel = "__sglang_inline_system_sentinel__";
  bool supported = false;
  try {
    qvac_grid::ChatTemplateOptions options;
    options.add_generation_prompt = false;
    options.request_json =
        R"({"messages":[{"role":"system","content":"t"},{"role":"user","content":"t"},)"
        R"({"role":"system","content":")" + std::string(kSentinel) +
        R"("},{"role":"user","content":"t"}],"add_generation_prompt":false})";
    supported = adapter.render_chat({}, options).find(kSentinel) != std::string::npos;
  } catch (const std::exception &) {
    supported = false;
  }
  cache.emplace(&adapter, supported);
  return supported;
}

// An input item as validation sees it: an `id` beside `content` is dropped and
// an input image without a detail gets "auto".
Ordered normalize_input_item_for_validation(Ordered item) {
  if (!item.is_object()) return item;
  if (const auto *id = member(item, "id");
      id && id->is_string() && present(item, "content"))
    item.erase("id");
  auto content = item.find("content");
  if (content == item.end() || !content->is_array()) return item;
  for (auto &part : *content) {
    if (!part.is_object() || part.value("type", Ordered()) != "input_image") continue;
    if (const auto *detail = member(part, "detail"); detail && !detail->is_null()) continue;
    part["detail"] = "auto";
  }
  return item;
}

// A Responses content part as a chat content part.
Ordered content_part_for_chat(const Ordered &part) {
  if (!part.is_object()) return part;
  const Ordered type = part.value("type", Ordered());
  if (type == "input_text" || type == "output_text") {
    Ordered text = Ordered::object();
    text["type"] = "text";
    text["text"] = part.contains("text") ? part.at("text") : Ordered("");
    return text;
  }
  if (type == "input_image") {
    Ordered url = Ordered::object();
    if (const auto *image_url = member(part, "image_url"); image_url && image_url->is_object())
      url = *image_url;
    else
      url["url"] = image_url ? *image_url : Ordered();
    if (!truthy(member(url, "detail")))
      url["detail"] = truthy(member(part, "detail")) ? part.at("detail") : Ordered("auto");
    for (const char *key : {"min_dynamic_patch", "max_dynamic_patch", "max_long_side_pixel"})
      if (part.contains(key) && !url.contains(key)) url[key] = part.at(key);
    Ordered result = Ordered::object();
    result["type"] = "image_url";
    result["image_url"] = std::move(url);
    return result;
  }
  if (type == "text") return part;
  if (type == "image_url") {
    Ordered result = part;
    const Ordered *image_url = member(part, "image_url");
    if (image_url && image_url->is_string()) {
      Ordered url = Ordered::object();
      url["url"] = *image_url;
      url["detail"] = part.value("detail", Ordered("auto"));
      result["image_url"] = std::move(url);
    } else if (image_url && image_url->is_object()) {
      Ordered url = *image_url;
      if (!truthy(member(url, "detail")))
        url["detail"] = truthy(member(part, "detail")) ? part.at("detail") : Ordered("auto");
      result["image_url"] = std::move(url);
    }
    return result;
  }
  return part;
}

// A tool output as text: an array's text parts, joined.
Ordered flatten_tool_output(const Ordered &output) {
  if (!output.is_array()) return output;
  std::string text;
  for (const auto &part : output)
    if (part.is_object()) {
      const auto found = part.find("text");
      if (found != part.end() && found->is_string()) text += found->get<std::string>();
    }
  return text;
}

// An assistant chat message carrying one function call.
Ordered chat_tool_call_message(const Ordered &message, const Ordered &name,
                               const std::string &arguments) {
  Ordered function = Ordered::object();
  function["name"] = name;
  function["arguments"] = arguments;
  Ordered call = Ordered::object();
  const Ordered *call_id = member(message, "call_id");
  call["id"] = truthy(call_id) ? *call_id : message.value("id", Ordered());
  call["type"] = "function";
  call["function"] = std::move(function);
  Ordered result = Ordered::object();
  result["role"] = "assistant";
  result["tool_calls"] = Ordered::array({std::move(call)});
  return result;
}

// Python repr() of a str, as an f-string's !r writes it.
std::string python_repr(const Ordered &value) {
  if (!value.is_string()) return dump(value);
  const auto &text = value.get_ref<const std::string &>();
  const char quote = text.find('\'') != std::string::npos && text.find('"') == std::string::npos ? '"' : '\'';
  std::string out(1, quote);
  for (const char c : text) {
    if (c == quote || c == '\\') out.push_back('\\');
    out.push_back(c);
  }
  out.push_back(quote);
  return out;
}

// One Responses input item as a chat message; null drops it.
Ordered message_for_chat(Ordered message) {
  if (!message.is_object()) return message;
  if (message.value("role", Ordered()) == "developer") {
    message["role"] = "system";
    message["content"] = responses::label_developer_content(message.value("content", Ordered()));
  }
  const Ordered type = message.value("type", Ordered());
  if (type == "function_call") {
    // A valid JSON-object string survives the template's json loads; a
    // truncated or dict-shaped echo becomes one.
    const Ordered *raw = member(message, "arguments");
    std::string arguments = "{}";
    if (raw && raw->is_string()) {
      const auto &text = raw->get_ref<const std::string &>();
      try {
        if (!text.empty() && Ordered::parse(text).is_object()) arguments = text;
      } catch (const Ordered::exception &) {
      }
    } else if (raw && raw->is_object()) {
      arguments = dump(*raw);
    }
    return chat_tool_call_message(message, message.value("name", Ordered()), arguments);
  }
  if (type == "custom_tool_call") {
    const Ordered *input = member(message, "input");
    return chat_tool_call_message(
        message, message.value("name", Ordered()),
        responses::encode_custom_tool_input(truthy(input) && input->is_string()
                                                ? input->get<std::string>()
                                                : std::string()));
  }
  if (type == "function_call_output" || type == "custom_tool_call_output") {
    Ordered tool = Ordered::object();
    tool["role"] = "tool";
    // A missing call_id fails the tool message's own validation.
    if (const auto *call_id = present(message, "call_id")) tool["tool_call_id"] = *call_id;
    tool["content"] = flatten_tool_output(message.value("output", Ordered("")));
    return tool;
  }
  if (type == "reasoning") {
    // The summary wins; content only when the summary is empty, then the
    // replayed encrypted state of a store=false client.
    const auto collect = [&](std::string_view key) {
      std::vector<std::string> texts;
      if (const auto *parts = present(message, key); parts && parts->is_array())
        for (const auto &entry : *parts)
          if (entry.is_object())
            if (const auto *text = member(entry, "text"); truthy(text) && text->is_string())
              texts.push_back(text->get<std::string>());
      return texts;
    };
    auto texts = collect("summary");
    if (texts.empty()) texts = collect("content");
    if (texts.empty())
      if (auto restored = responses::decode_reasoning_state(message.value("encrypted_content", Ordered()));
          restored && !restored->empty())
        texts.push_back(std::move(*restored));
    if (texts.empty()) return Ordered();
    std::string joined;
    for (std::size_t i = 0; i < texts.size(); ++i) joined += (i ? "\n" : "") + texts[i];
    Ordered result = Ordered::object();
    result["role"] = "assistant";
    result["reasoning_content"] = std::move(joined);
    return result;
  }
  if (!type.is_null() && type != "message")
    throw std::invalid_argument("Unsupported Responses API input item type: " + python_repr(type));
  Ordered result = Ordered::object();
  for (const auto &[key, value] : message.items()) {
    if (value.is_null() || key == "id" || key == "status" || key == "type") continue;
    if (key == "content" && value.is_array()) {
      Ordered parts = Ordered::array();
      for (const auto &part : value) parts.push_back(content_part_for_chat(part));
      result[key] = std::move(parts);
    } else {
      result[key] = value;
    }
  }
  return result;
}

// Merges consecutive assistant messages: one assistant block per turn.
Ordered merge_consecutive_assistant_messages(const Ordered &messages) {
  const auto keys_are = [](const Ordered &object, std::initializer_list<std::string_view> keys) {
    if (!object.is_object() || object.size() != keys.size()) return false;
    for (const auto key : keys)
      if (!object.contains(std::string(key))) return false;
    return true;
  };
  const auto phase = [](const Ordered &object) { return object.value("phase", Ordered()); };
  const auto as_parts = [](const Ordered &content) {
    if (content.is_array()) return content;
    Ordered parts = Ordered::array();
    if (content.is_string() && !content.get_ref<const std::string &>().empty()) {
      Ordered text = Ordered::object();
      text["type"] = "text";
      text["text"] = content;
      parts.push_back(std::move(text));
    }
    return parts;
  };
  Ordered merged = Ordered::array();
  for (const auto &message : messages) {
    const bool assistant = message.is_object() && message.value("role", Ordered()) == "assistant";
    if (assistant && !merged.empty() && merged.back().is_object() &&
        merged.back().value("role", Ordered()) == "assistant" &&
        (phase(merged.back()) == phase(message) ||
         keys_are(merged.back(), {"role", "reasoning_content"}) ||
         (phase(merged.back()) == "commentary" && keys_are(message, {"role", "tool_calls"})))) {
      Ordered &previous = merged.back();
      if (const auto *value = present(message, "phase")) previous["phase"] = *value;
      const Ordered new_content = message.value("content", Ordered());
      if (!new_content.is_null() && new_content != "") {
        const Ordered previous_content = previous.value("content", Ordered());
        if (previous_content.is_null() || previous_content == "") {
          previous["content"] = new_content;
        } else if (previous_content.is_string() && new_content.is_string()) {
          previous["content"] = previous_content.get<std::string>() + "\n\n" +
                                new_content.get<std::string>();
        } else {
          Ordered parts = as_parts(previous_content);
          for (const auto &part : as_parts(new_content)) parts.push_back(part);
          previous["content"] = std::move(parts);
        }
      }
      if (const auto *calls = member(message, "tool_calls"); truthy(calls)) {
        Ordered all = truthy(member(previous, "tool_calls")) ? previous.at("tool_calls") : Ordered::array();
        for (const auto &call : *calls) all.push_back(call);
        previous["tool_calls"] = std::move(all);
      }
      if (const auto *reasoning = member(message, "reasoning_content"); truthy(reasoning)) {
        const auto *before = member(previous, "reasoning_content");
        previous["reasoning_content"] =
            truthy(before) ? before->get<std::string>() + "\n" + reasoning->get<std::string>()
                           : reasoning->get<std::string>();
      }
      continue;
    }
    merged.push_back(message);
  }
  return merged;
}

// The chat messages for the instructions and input items (no stored response
// history).
Ordered construct_input_messages(const Ordered &request, const Ordered &history,
                                 bool inline_system) {
  Ordered messages = Ordered::array();
  if (const auto *instructions = member(request, "instructions"); truthy(instructions)) {
    Ordered system = Ordered::object();
    system["role"] = "system";
    system["content"] = *instructions;
    messages.push_back(std::move(system));
  }
  for (const auto &item : history) {
    Ordered normalized = message_for_chat(item);
    if (!normalized.is_null()) messages.push_back(std::move(normalized));
  }
  messages = merge_consecutive_assistant_messages(messages);
  if (inline_system) return messages;
  // Most chat templates expect one leading system message.
  std::vector<std::string> system_chunks;
  Ordered others = Ordered::array();
  for (const auto &message : messages) {
    if (message.is_object() && message.value("role", Ordered()) == "system") {
      const Ordered content = message.value("content", Ordered());
      if (content.is_string()) {
        system_chunks.push_back(content.get<std::string>());
      } else if (content.is_array()) {
        for (const auto &part : content)
          if (part.is_object())
            if (const auto *text = member(part, "text"); text && text->is_string())
              system_chunks.push_back(text->get<std::string>());
      }
    } else {
      others.push_back(message);
    }
  }
  if (system_chunks.empty()) return others;
  std::string joined;
  for (std::size_t i = 0; i < system_chunks.size(); ++i)
    joined += (i ? "\n\n" : "") + system_chunks[i];
  Ordered system = Ordered::object();
  system["role"] = "system";
  system["content"] = std::move(joined);
  Ordered result = Ordered::array({std::move(system)});
  for (auto &message : others) result.push_back(std::move(message));
  return result;
}

// A tool as the response echoes it: declared fields, then the extra ones.
Ordered tool_echo(const Ordered &tool) {
  Ordered echo = Ordered::object();
  echo["type"] = tool.at("type");
  for (const char *key : {"name", "description", "parameters"})
    echo[key] = tool.value(key, Ordered());
  echo["strict"] = tool.value("strict", Ordered(false));
  for (const char *key : {"tools", "defer_loading", "format"}) echo[key] = tool.value(key, Ordered());
  for (const auto &[key, value] : tool.items())
    if (!echo.contains(key)) echo[key] = value;
  return echo;
}

// The text config as the response echoes it, unset fields omitted.
Ordered text_echo(const Ordered &text) {
  Ordered echo = Ordered::object();
  if (const auto *format = present(text, "format")) {
    const auto type = format->value("type", std::string());
    Ordered out = Ordered::object();
    if (type == "json_schema") {
      for (const char *key : {"name", "schema"}) out[key] = format->at(key);
      out["type"] = type;
      for (const char *key : {"description", "strict"})
        if (const auto *value = present(*format, key)) out[key] = *value;
    } else {
      out["type"] = type;
    }
    echo["format"] = std::move(out);
  }
  if (const auto *verbosity = present(text, "verbosity")) echo["verbosity"] = *verbosity;
  return echo;
}

std::string effective_choice_name(const Ordered &tool_choice) {
  if (const auto *name = present(tool_choice, "name"); name && name->is_string() &&
                                                       !name->get_ref<const std::string &>().empty())
    return name->get<std::string>();
  if (const auto *function = present(tool_choice, "function"); function && function->is_object())
    if (const auto *name = present(*function, "name"); name && name->is_string())
      return name->get<std::string>();
  return {};
}

// The effective tool_choice: only a named function/custom tool survives of
// the object forms.
Ordered effective_tool_choice(const Ordered &tool_choice) {
  if (!tool_choice.is_object()) return tool_choice;
  const auto name = effective_choice_name(tool_choice);
  const Ordered type = tool_choice.value("type", Ordered());
  if ((type == "function" || type == "custom") && !name.empty()) {
    Ordered choice = Ordered::object();
    choice["type"] = type;
    choice["name"] = name;
    if (tool_choice.contains("namespace")) choice["namespace"] = tool_choice.at("namespace");
    return choice;
  }
  return "auto";
}

}  // namespace

std::string responses_error_json(int status, std::string_view message, std::string_view type,
                                 const std::optional<std::string> &param) {
  Ordered error = Ordered::object();
  error["message"] = std::string(message);
  error["type"] = std::string(type);
  error["param"] = param ? Ordered(*param) : Ordered();
  error["code"] = status;
  Ordered envelope = Ordered::object();
  envelope["error"] = std::move(error);
  return dump(envelope);
}

std::string convert_responses_request(std::string_view body,
                                      const qvac_grid::ServingModelAdapter &serving_adapter,
                                      const qvac_grid::ChatParsers &parsers,
                                      std::string_view served_model,
                                      std::shared_ptr<ResponsesRequestState> &state_out) {
  Ordered request = Ordered::parse(body);
  if (!request.is_object()) validation_error("Input should be a valid dictionary");
  auto state = std::make_shared<ResponsesRequestState>();

  // --- Request validation (before create_responses) ---
  if (const auto *id = present(request, "request_id")) {
    expect(id->is_string(), "request_id", "a valid string");
    state->response_id = id->get<std::string>();
  } else {
    state->response_id = "resp_" + uuid4_hex();
  }
  for (const char *field : {"instructions", "model", "previous_response_id", "user"})
    expect_optional_string(request, field);
  for (const char *field : {"background", "parallel_tool_calls", "store", "stream"})
    expect_optional_bool(request, field);
  for (const char *field : {"temperature", "top_p", "min_p", "repetition_penalty"})
    expect_optional_number(request, field);
  for (const char *field : {"max_output_tokens", "max_tool_calls", "top_logprobs", "top_k",
                            "priority", "routed_dp_rank", "data_parallel_rank"})
    expect_optional_integer(request, field);
  for (const char *field : {"frequency_penalty", "presence_penalty"})
    if (const auto *value = member(request, field))
      expect(value->is_number() && !value->is_boolean(), field, "a valid number");
  for (const char *field : {"metadata", "chat_template_kwargs"})
    if (const auto *value = present(request, field))
      expect(value->is_object(), field, "a valid dictionary");
  if (const auto *stop = present(request, "stop")) {
    bool valid = stop->is_string();
    if (stop->is_array()) {
      valid = true;
      for (const auto &item : *stop) valid = valid && item.is_string();
    }
    expect(valid, "stop", "a valid string or a list of strings");
  }
  if (const auto *truncation = member(request, "truncation"); truncation && !truncation->is_null())
    expect(*truncation == "auto" || *truncation == "disabled", "truncation", "'auto' or 'disabled'");
  // reasoning: effort "none" turns thinking off through
  // chat_template_kwargs, then the object is validated.
  std::optional<std::string> effort;
  std::optional<std::string> summary;
  // A copy: inserting chat_template_kwargs below can reallocate `request`.
  const Ordered *reasoning_member = present(request, "reasoning");
  const Ordered reasoning_value = reasoning_member ? *reasoning_member : Ordered();
  const Ordered *reasoning = reasoning_member ? &reasoning_value : nullptr;
  if (reasoning) {
    expect(reasoning->is_object(), "reasoning", "a valid dictionary");
    const Ordered *none_check = present(*reasoning, "effort");
    if (!truthy(none_check)) none_check = present(*reasoning, "reasoning_effort");
    if (none_check && *none_check == "none") {
      Ordered kwargs = Ordered::object();
      kwargs["thinking"] = false;
      kwargs["enable_thinking"] = false;
      if (const auto *existing = present(request, "chat_template_kwargs"))
        for (const auto &[key, value] : existing->items()) kwargs[key] = value;
      request["chat_template_kwargs"] = std::move(kwargs);
    }
    if (const auto *value = member(*reasoning, "effort")) {
      if (!value->is_null()) {
        expect(value->is_string() && one_of(value->get<std::string>(), kReasoningEffortTiers),
               "reasoning.effort",
               "'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'ultra' or 'max'");
        effort = value->get<std::string>();
      }
    } else {
      effort = "medium";
    }
    if (const auto *value = present(*reasoning, "summary")) {
      expect(*value == "auto" || *value == "concise" || *value == "detailed",
             "reasoning.summary", "'auto', 'concise' or 'detailed'");
      summary = value->get<std::string>();
    }
  }
  const Ordered *input = member(request, "input");
  if (!input) validation_error("input: Field required");
  Ordered history = Ordered::array();
  if (input->is_string()) {
    Ordered user = Ordered::object();
    user["role"] = "user";
    user["content"] = *input;
    history.push_back(std::move(user));
  } else {
    expect(input->is_array(), "input", "a valid string or a list of items");
    for (const auto &item : *input) {
      expect(item.is_object(), "input", "a list of objects");
      history.push_back(normalize_input_item_for_validation(item));
    }
  }
  Ordered tools = Ordered::array();
  if (const auto *value = present(request, "tools")) {
    expect(value->is_array(), "tools", "a valid list");
    for (const auto &tool : *value) {
      expect(tool.is_object(), "tools", "a list of objects");
      const auto *type = member(tool, "type");
      expect(type && type->is_string() && one_of(type->get<std::string>(), kToolTypes),
             "tools.type", "a supported tool type");
      expect_optional_string(tool, "name");
      expect_optional_string(tool, "description");
      if (const auto *strict = member(tool, "strict"))
        expect(strict->is_boolean(), "tools.strict", "a valid boolean");
      for (const char *field : {"parameters", "format"})
        if (const auto *object = present(tool, field))
          expect(object->is_object(), std::string("tools.") + field, "a valid dictionary");
      if (const auto *members = present(tool, "tools"))
        expect(members->is_array(), "tools.tools", "a valid list");
      if (*type == "function" && !truthy(member(tool, "name")))
        validation_error("tools: Value error, Function tools must include a name.");
      tools.push_back(tool);
    }
  }
  Ordered tool_choice = "auto";
  if (const auto *value = member(request, "tool_choice")) {
    expect(value->is_object() ||
               (value->is_string() && (*value == "auto" || *value == "required" || *value == "none")),
           "tool_choice", "'auto', 'required', 'none' or a dictionary");
    tool_choice = *value;
  }
  bool include_logprobs = false;
  if (const auto *include = present(request, "include")) {
    expect(include->is_array(), "include", "a valid list");
    for (const auto &value : *include) {
      expect(value.is_string() && one_of(value.get<std::string>(), kIncludeValues), "include",
             "a supported include value");
      if (value == "message.output_text.logprobs") include_logprobs = true;
      if (value == "reasoning.encrypted_content") state->include_encrypted_reasoning = true;
    }
  }
  if (const auto *text = present(request, "text")) {
    expect(text->is_object(), "text", "a valid dictionary");
    if (const auto *format = present(*text, "format")) {
      expect(format->is_object(), "text.format", "a valid dictionary");
      const Ordered type = format->value("type", Ordered());
      expect(type == "text" || type == "json_object" || type == "json_schema", "text.format.type",
             "'text', 'json_object' or 'json_schema'");
      if (type == "json_schema") {
        expect(present(*format, "name") && format->at("name").is_string(), "text.format.name",
               "a valid string");
        expect(present(*format, "schema") && format->at("schema").is_object(), "text.format.schema",
               "a valid dictionary");
      }
    }
  }
  const bool stream = truthy(member(request, "stream"));

  // --- create_responses ---
  if (std::any_of(tools.begin(), tools.end(), [](const Ordered &tool) { return tool.at("type") == "shell"; }))
    request_error("Shell tools are not supported by this model", "tools");
  const auto store_disabled = [](std::string param) {
    request_error("Response store is disabled. Stateful Responses require "
                  "--enable-response-store on a standalone server; response storage "
                  "is unavailable in PD mode.",
                  std::move(param));
  };
  if (present(request, "previous_response_id")) store_disabled("previous_response_id");
  if (truthy(member(request, "background"))) store_disabled("background");
  if (const auto *model = present(request, "model")) {
    // The served name, or `base:adapter` of it (the whole served name
    // matches first).
    const auto &name = model->get_ref<const std::string &>();
    const std::string served(served_model);
    std::optional<std::string> adapter;
    if (name != served) {
      if (name.starts_with(served + ":"))
        adapter = name.substr(served.size() + 1);
      else if (const auto colon = name.find(':');
               colon != std::string::npos && name.substr(0, colon) == served)
        adapter = name.substr(colon + 1);
      else
        request_error("The model '" + name + "' does not exist", "model", 404);
    }
    // The adapter then fails as a lora_path does: this server loads no LoRA.
    if (adapter && !adapter->empty())
      request_error("LoRA adapter '" + *adapter + "' was requested, but LoRA is not enabled. "
                    "Please launch the server with --enable-lora flag and preload adapters "
                    "using --lora-paths or /load_lora_adapter endpoint.");
    state->model = name;
  }
  const auto is_callable = [](const Ordered &tool) {
    return tool.at("type") == "function" || tool.at("type") == "custom";
  };
  if (tool_choice == "required" && std::none_of(tools.begin(), tools.end(), is_callable))
    request_error("tool_choice=\"required\" requires at least one tool with "
                  "type=\"function\" or type=\"custom\"; other built-in tool types "
                  "cannot be forced.");
  const Ordered effective_choice = effective_tool_choice(tool_choice);
  if (effective_choice.is_object()) {
    const auto name = effective_choice.at("name").get<std::string>();
    if (std::none_of(tools.begin(), tools.end(), [&](const Ordered &tool) {
          return is_callable(tool) && tool.value("name", Ordered()) == name;
        }))
      request_error("Tool '" + name + "' is not declared in tools", "tool_choice");
  }
  if (stream && include_logprobs)
    request_error("logprobs are not supported in streaming mode", "logprobs");

  // --- The chat request ---
  Ordered chat = Ordered::object();
  try {
    chat["messages"] = construct_input_messages(request, history,
                                                supports_inline_system(serving_adapter));
  } catch (const std::invalid_argument &error) {
    // create_responses reports preprocessing errors as f"{e} {e.__cause__}".
    request_error(std::string(error.what()) + " None");
  }
  // The chat request's `model` is a required string, so an omitted model
  // fails its pydantic validation, reported like any preprocessing error.
  if (!present(request, "model"))
    request_error("1 validation error for ChatCompletionRequest\nmodel\n  Input should be a "
                  "valid string [type=string_type, input_value=None, input_type=NoneType]\n"
                  "    For further information visit "
                  "https://errors.pydantic.dev/2.14/v/string_type None");
  chat["stream"] = stream;
  // The chat tools: function tools, and custom tools shimmed as single-string
  // function tools.
  Ordered chat_tools = Ordered::array();
  for (const auto &tool : tools) {
    const Ordered type = tool.at("type");
    Ordered description, parameters;
    if (type == "function") {
      description = tool.value("description", Ordered());
      parameters = tool.value("parameters", Ordered());
    } else if (type == "custom" && truthy(member(tool, "name"))) {
      const auto folded = responses::custom_tool_description(tool.value("description", Ordered()),
                                                            tool.value("format", Ordered()));
      description = folded ? Ordered(*folded) : Ordered();
      parameters = responses::custom_tool_parameters();
      state->custom_tool_names.push_back(tool.at("name").get<std::string>());
    } else {
      continue;
    }
    Ordered function = Ordered::object();
    function["name"] = tool.at("name");
    function["description"] = std::move(description);
    function["parameters"] = std::move(parameters);
    function["strict"] = tool.value("strict", Ordered(false));
    Ordered chat_tool = Ordered::object();
    chat_tool["type"] = "function";
    chat_tool["function"] = std::move(function);
    chat_tools.push_back(std::move(chat_tool));
  }
  if (!chat_tools.empty()) {
    chat["tools"] = chat_tools;
    if (effective_choice.is_object()) {
      // A named choice is nested the way chat expects.
      Ordered function = Ordered::object();
      function["name"] = effective_choice.at("name");
      Ordered nested = Ordered::object();
      nested["type"] = "function";
      nested["function"] = std::move(function);
      chat["tool_choice"] = std::move(nested);
    } else {
      chat["tool_choice"] = effective_choice;
    }
  } else {
    chat["tool_choice"] = "none";
  }
  const Ordered *parallel = present(request, "parallel_tool_calls");
  state->parallel_tool_calls = parallel ? parallel->get<bool>() : true;
  chat["parallel_tool_calls"] = state->parallel_tool_calls;
  if (const auto *stop = present(request, "stop")) chat["stop"] = *stop;
  if (effort) chat["reasoning_effort"] = *effort;
  if (const auto *kwargs = present(request, "chat_template_kwargs"))
    chat["chat_template_kwargs"] = *kwargs;
  // Sampling parameters: request values, then the model's generation config
  // (--sampling-defaults model), then the API defaults.
  for (const char *field : {"temperature", "top_p", "top_k", "min_p", "repetition_penalty"})
    if (const auto *value = present(request, field)) chat[field] = *value;
  for (const char *field : {"frequency_penalty", "presence_penalty"})
    if (const auto *value = present(request, field)) chat[field] = *value;
  if (const auto *text = present(request, "text"))
    if (const auto *format = present(*text, "format")) {
      if (format->value("type", Ordered()) == "json_object") {
        chat["response_format"] = Ordered::object();
        chat["response_format"]["type"] = "json_object";
      } else if (format->value("type", Ordered()) == "json_schema") {
        Ordered json_schema = Ordered::object();
        json_schema["name"] = format->at("name");
        json_schema["schema"] = format->at("schema");
        Ordered response_format = Ordered::object();
        response_format["type"] = "json_schema";
        response_format["json_schema"] = std::move(json_schema);
        chat["response_format"] = std::move(response_format);
      }
    }
  if (include_logprobs) {
    chat["logprobs"] = true;
    const auto *top = present(request, "top_logprobs");
    chat["top_logprobs"] = top ? *top : Ordered(0);
  }
  // The token budget: max_output_tokens less two tokens of headroom for
  // BOS/EOS (a negative budget is rejected); unset, the scheduler bounds the
  // budget by the context.
  if (const auto *value = present(request, "max_output_tokens")) {
    const std::int64_t budget = (value->is_number_integer()
                                     ? value->get<std::int64_t>()
                                     : static_cast<std::int64_t>(value->get<double>())) - 2;
    if (budget < 0)
      request_error("max_new_tokens must be at least 0, got " + std::to_string(budget) + ".");
  }
  for (const char *field : {"priority", "routed_dp_rank", "data_parallel_rank"})
    if (const auto *value = present(request, field)) chat[field] = *value;

  // --- What the response echoes and the output needs ---
  Ordered tools_echo = Ordered::array();
  for (const auto &tool : tools) tools_echo.push_back(tool_echo(tool));
  state->tools_json = dump(tools_echo);
  state->tool_choice_json = dump(effective_choice);
  if (const auto *value = present(request, "instructions")) state->instructions_json = dump(*value);
  if (const auto *value = present(request, "max_output_tokens")) {
    state->max_output_tokens = value->is_number_integer()
                                   ? value->get<std::int64_t>()
                                   : static_cast<std::int64_t>(value->get<double>());
    state->max_output_tokens_json = std::to_string(*state->max_output_tokens);
  }
  Ordered reasoning_echo = Ordered::object();
  reasoning_echo["effort"] = effort && one_of(*effort, kEchoableEfforts) ? Ordered(*effort) : Ordered();
  reasoning_echo["summary"] = Ordered();
  state->reasoning_json = dump(reasoning_echo);
  if (const auto *store = member(request, "store")) state->store_json = dump(*store);
  if (const auto *value = present(request, "temperature")) {
    state->temperature_json = number_echo(*value);
    state->explicit_temperature = true;
  }
  if (const auto *value = present(request, "top_p")) state->top_p_json = number_echo(*value);
  if (const auto *value = member(request, "truncation")) state->truncation_json = dump(*value);
  if (const auto *value = present(request, "user")) state->user_json = dump(*value);
  if (const auto *value = present(request, "metadata"); value && !value->empty())
    state->metadata_json = dump(*value);
  if (const auto *text = present(request, "text")) state->text_json = dump(text_echo(*text));
  state->include_output_logprobs = include_logprobs;
  state->wants_summary = summary.has_value();
  state->can_call_tools = !chat_tools.empty() && effective_choice != "none";
  // Required/named output is the generic JSON array when no tool-call parser
  // is configured.
  state->parse_required_json =
      !chat_tools.empty() && parsers.tool_call_parser.empty() &&
      (effective_choice == "required" || effective_choice.is_object());
  state_out = std::move(state);
  return dump(chat);
}

void finish_responses_request(GenerationRequest &result,
                              std::shared_ptr<const ResponsesRequestState> state,
                              std::uint32_t context_length, std::uint32_t num_reserved_tokens) {
  result.endpoint = EndpointKind::Responses;
  result.request_id = state->response_id;
  // The completion budget (max_output_tokens - 2), checked against the
  // context length together with the input and reserved tokens.
  if (state->max_output_tokens) {
    const auto budget = static_cast<std::uint64_t>(*state->max_output_tokens - 2);
    const std::uint64_t input_token_num = result.prompt_token_ids.size() + num_reserved_tokens;
    if (budget + input_token_num > context_length)
      throw ResponsesHttpError(
          400, "Requested token count exceeds the model's maximum context length of " +
                   std::to_string(context_length) + " tokens. You requested a total of " +
                   std::to_string(budget + input_token_num) + " tokens: " +
                   std::to_string(input_token_num) +
                   " tokens from the input messages and " + std::to_string(budget) +
                   " tokens for the completion. Please reduce the number of tokens in the "
                   "input messages or the completion to fit within the limit.");
    result.requested_max_new_tokens = static_cast<std::uint32_t>(budget);
    result.max_new_tokens = static_cast<std::uint32_t>(budget);
  }
  // _DEFAULT_SAMPLING_PARAMS: temperature 0.7 when neither the request nor
  // the generation config sets it.
  if (!state->explicit_temperature) result.sampling.default_temperature = 0.7F;
  result.responses = std::move(state);
}

namespace {

struct OutputCall {
  std::size_t index = 0;
  std::string name;
  std::string arguments;
};
struct ParsedOutput {
  std::string reasoning;
  std::string content;
  std::vector<OutputCall> calls;
};

// Required-tool JSON output: an object or array of {name, parameters}.
std::pair<std::string, std::vector<OutputCall>> parse_required_tool_json(std::string content) {
  std::vector<OutputCall> calls;
  try {
    Ordered data = Ordered::parse(content);
    if (data.is_object()) data = Ordered::array({data});
    if (data.is_array()) {
      for (const auto &tool : data) {
        if (!tool.is_object() || !tool.contains("name")) continue;
        OutputCall call;
        call.index = calls.size();
        call.name = tool.at("name").is_string() ? tool.at("name").get<std::string>() : dump(tool.at("name"));
        call.arguments = responses::python_json_dumps(tool.value("parameters", Ordered::object()));
        calls.push_back(std::move(call));
      }
      content.clear();
    }
  } catch (const std::exception &) {
  }
  return {std::move(content), std::move(calls)};
}

bool is_custom(const ResponsesRequestState &state, std::string_view name) {
  return std::find(state.custom_tool_names.begin(), state.custom_tool_names.end(), name) !=
         state.custom_tool_names.end();
}

Ordered reasoning_item(const ResponsesRequestState &state, const std::string &text,
                       const std::string &id, std::string_view status) {
  Ordered item = Ordered::object();
  item["id"] = id;
  item["summary"] = Ordered::array();
  if (state.wants_summary)
    item["summary"].push_back(Ordered{{"text", text}, {"type", "summary_text"}});
  item["type"] = "reasoning";
  item["content"] = Ordered::array({Ordered{{"text", text}, {"type", "reasoning_text"}}});
  item["encrypted_content"] = state.include_encrypted_reasoning
                                  ? Ordered(responses::encode_reasoning_state(text))
                                  : Ordered();
  item["status"] = std::string(status);
  return item;
}
Ordered output_text_part(const std::string &text, Ordered logprobs) {
  Ordered part = Ordered::object();
  part["annotations"] = Ordered::array();
  part["text"] = text;
  part["type"] = "output_text";
  part["logprobs"] = std::move(logprobs);
  return part;
}
Ordered message_item(const std::string &id, Ordered content, std::string_view status,
                     std::string_view phase) {
  Ordered item = Ordered::object();
  item["id"] = id;
  item["content"] = std::move(content);
  item["role"] = "assistant";
  item["status"] = std::string(status);
  item["type"] = "message";
  item["phase"] = std::string(phase);
  return item;
}
Ordered function_call_item(const std::string &arguments, const std::string &call_id,
                           const std::string &name, const std::string &id,
                           std::string_view status) {
  Ordered item = Ordered::object();
  item["arguments"] = arguments;
  item["call_id"] = call_id;
  item["name"] = name;
  item["type"] = "function_call";
  item["id"] = id;
  item["status"] = std::string(status);
  return item;
}
Ordered custom_call_item(const std::string &call_id, const std::string &input,
                         const std::string &name, const std::string &id) {
  Ordered item = Ordered::object();
  item["call_id"] = call_id;
  item["input"] = input;
  item["name"] = name;
  item["type"] = "custom_tool_call";
  item["id"] = id;
  return item;
}

std::string_view status_from_finish(const FinishInfo &finish) {
  switch (finish.type) {
  case FinishInfo::Type::Length: return "incomplete";
  case FinishInfo::Type::Abort: return "failed";
  case FinishInfo::Type::Stop: return "completed";
  }
  return "completed";
}
Ordered error_from_finish(const FinishInfo &finish) {
  if (finish.type != FinishInfo::Type::Abort) return Ordered();
  Ordered error = Ordered::object();
  error["code"] = "server_error";
  error["message"] = finish.message.empty() ? std::string("Generation aborted") : finish.message;
  return error;
}

// The response's usage object.
Ordered usage_object(std::size_t prompt, std::size_t completion, std::size_t cached,
                     std::size_t reasoning) {
  Ordered usage = Ordered::object();
  usage["input_tokens"] = prompt;
  usage["input_tokens_details"] = Ordered{{"cached_tokens", cached}, {"cache_write_tokens", 0}};
  usage["output_tokens"] = completion;
  usage["output_tokens_details"] = Ordered{{"reasoning_tokens", reasoning}};
  usage["total_tokens"] = prompt + completion;
  return usage;
}

// The response object: the echoed request fields plus the status-derived
// fields.
Ordered response_object(const ResponsesRequestState &state, std::int64_t created, Ordered output,
                        std::string_view status, Ordered usage, Ordered error) {
  const auto text_only = [&] {
    if (output.empty()) return false;
    for (const auto &item : output) {
      if (item.value("type", Ordered()) != "message") return false;
      for (const auto &part : item.value("content", Ordered::array()))
        if (part.value("type", Ordered()) != "output_text") return false;
    }
    return true;
  };
  Ordered response = Ordered::object();
  response["id"] = state.response_id;
  response["object"] = "response";
  response["created_at"] = created;
  response["model"] = state.model;
  const bool text = text_only();
  response["output"] = std::move(output);
  response["status"] = std::string(status);
  response["usage"] = std::move(usage);
  response["parallel_tool_calls"] = state.parallel_tool_calls;
  response["tool_choice"] = Ordered::parse(state.tool_choice_json);
  response["tools"] = Ordered::parse(state.tools_json);
  response["error"] = std::move(error);
  response["incomplete_details"] =
      status == "incomplete" ? Ordered{{"reason", "max_output_tokens"}} : Ordered();
  response["instructions"] = Ordered::parse(state.instructions_json);
  response["max_output_tokens"] = Ordered::parse(state.max_output_tokens_json);
  response["previous_response_id"] = Ordered();
  response["reasoning"] = Ordered::parse(state.reasoning_json);
  response["store"] = Ordered::parse(state.store_json);
  response["temperature"] = Ordered::parse(state.temperature_json);
  response["text"] = !state.text_json.empty()
                         ? Ordered::parse(state.text_json)
                         : (text ? Ordered{{"format", Ordered{{"type", "text"}}}} : Ordered());
  response["top_p"] = Ordered::parse(state.top_p_json);
  response["truncation"] = Ordered::parse(state.truncation_json);
  response["user"] = Ordered::parse(state.user_json);
  response["metadata"] = Ordered::parse(state.metadata_json);
  return response;
}

// Output-text logprobs: every generated token, top alternatives keyed by
// their text (a repeated text keeps its first position and last value).
Ordered output_logprobs(const std::vector<qvac_grid::GenerationEvent::TokenLogprob> &entries,
                        qvac_grid::NativeDetokenizerManager &detokenizer) {
  const auto bytes = [](const std::string &token) {
    Ordered list = Ordered::array();
    for (const unsigned char c : token) list.push_back(static_cast<int>(c));
    return list;
  };
  Ordered result = Ordered::array();
  for (const auto &entry : entries) {
    const std::string token = detokenizer.decode({entry.token_id}, false);
    Ordered top = Ordered::array();
    std::map<std::string, std::size_t> positions;
    for (const auto &[id, logprob] : entry.top_logprobs) {
      const std::string text = detokenizer.decode({id}, false);
      if (const auto found = positions.find(text); found != positions.end()) {
        top[found->second]["logprob"] = logprob;
        continue;
      }
      positions.emplace(text, top.size());
      top.push_back(Ordered{{"token", text}, {"bytes", bytes(text)}, {"logprob", logprob}});
    }
    Ordered item = Ordered::object();
    item["token"] = token;
    item["bytes"] = bytes(token);
    item["logprob"] = entry.logprob;
    item["top_logprobs"] = std::move(top);
    result.push_back(std::move(item));
  }
  return result;
}

ParsedOutput parse_final_output(const ChoiceOutput &choice, const GenerationRequest &request) {
  ParsedOutput parsed;
  if (request.output_parser) {
    const auto parser = request.output_parser();
    const qvac_grid::ChatOutputDelta delta =
        parser->finish(choice.result.output_token_ids, chat_output_finish(choice.finish),
                       request.no_stop_trim);
    parsed.reasoning = delta.reasoning;
    parsed.content = delta.content;
    std::map<std::size_t, OutputCall> calls;
    for (const auto &piece : delta.tool_calls) {
      auto &call = calls[piece.index];
      call.index = piece.index;
      if (piece.name) call.name = *piece.name;
      call.arguments += piece.arguments;
    }
    for (auto &[index, call] : calls) parsed.calls.push_back(std::move(call));
  } else {
    const qvac_grid::ParsedAssistantOutput output = qvac_grid::parse_chat_output(
        choice.result.text, request.tools, reasoning_parse_options(request), request.parsers);
    parsed.reasoning = output.reasoning_content;
    parsed.content = output.content;
    for (std::size_t index = 0; index < output.tool_calls.size(); ++index)
      parsed.calls.push_back({index, output.tool_calls[index].name,
                              output.tool_calls[index].arguments_json});
  }
  if (request.responses->parse_required_json && !parsed.content.empty() && parsed.calls.empty())
    std::tie(parsed.content, parsed.calls) = parse_required_tool_json(std::move(parsed.content));
  return parsed;
}

}  // namespace

std::string responses_response_json(const ChoiceOutput &choice, const GenerationRequest &request,
                                    std::int64_t created,
                                    qvac_grid::NativeDetokenizerManager &detokenizer) {
  const ResponsesRequestState &state = *request.responses;
  const ParsedOutput parsed = parse_final_output(choice, request);
  // Output items: the reasoning, the message, then the calls.
  Ordered output = Ordered::array();
  if (!parsed.reasoning.empty())
    output.push_back(reasoning_item(state, parsed.reasoning, "rs_" + uuid4_hex(), "completed"));
  if (!parsed.content.empty()) {
    Ordered logprobs = state.include_output_logprobs
                           ? output_logprobs(choice.result.output_logprobs, detokenizer)
                           : Ordered();
    output.push_back(message_item("msg_" + uuid4_hex(),
                                  Ordered::array({output_text_part(parsed.content, std::move(logprobs))}),
                                  "completed", parsed.calls.empty() ? "final_answer" : "commentary"));
  }
  for (const auto &call : parsed.calls) {
    if (is_custom(state, call.name))
      output.push_back(custom_call_item(new_tool_call_id(), responses::decode_custom_tool_input(call.arguments),
                                        call.name, "ctc_" + uuid4_hex().substr(0, 8)));
    else
      output.push_back(function_call_item(call.arguments, new_tool_call_id(), call.name,
                                          "fc_" + uuid4_hex().substr(0, 8), "completed"));
  }
  const std::size_t prompt_tokens = request.prompt_token_ids.size();
  return dump(response_object(
      state, created, std::move(output), status_from_finish(choice.finish),
      usage_object(prompt_tokens, choice.completion_tokens, choice.cached_tokens,
                   choice.reasoning_tokens),
      error_from_finish(choice.finish)));
}

struct ResponsesStream::Impl {
  struct CallState {
    std::string item_id, call_id, name, arguments, payload;
    std::int64_t output_index = 0;
    bool custom = false, added = false, done = false;
  };
  struct ItemState {
    bool open = false;
    std::string item_id;
    std::int64_t output_index = -1;
    std::string text;
  };

  int client;
  const GenerationRequest &request;
  const ResponsesRequestState &state;
  std::int64_t created;
  std::int64_t sequence_number = 0;
  std::int64_t current_output_index = -1;
  ItemState reasoning, message;
  std::map<std::size_t, CallState> calls;
  std::vector<std::size_t> call_order;
  Ordered emitted_items = Ordered::array();
  std::vector<Ordered> pending;
  std::string required_buffer;
  bool ended = false;

  Impl(int client, const GenerationRequest &request, std::int64_t created)
      : client(client), request(request), state(*request.responses), created(created) {}

  void write(const Ordered &payload) {
    write_chunk(client, "event: " + payload.at("type").get<std::string>() + "\ndata: " +
                            dump(payload) + "\n\n");
  }
  // responses_stream_generator_non_harmony's wrapper: once a message item
  // opens, hold the events until a tool call follows (phase commentary) or
  // the response ends (final_answer).
  void forward(Ordered payload) {
    if (!state.can_call_tools) {
      write(payload);
      return;
    }
    const std::string type = payload.at("type").get<std::string>();
    std::string item_type;
    if (const auto *item = present(payload, "item")) item_type = item->value("type", std::string());
    const bool opens_item = type == "response.output_item.added";
    if (!pending.empty() || (opens_item && item_type == "message")) {
      pending.push_back(std::move(payload));
      const bool tool_follows = opens_item && (item_type == "function_call" ||
                                               item_type == "custom_tool_call" ||
                                               item_type == "shell_call");
      const bool terminal = type == "response.completed" || type == "response.incomplete" ||
                            type == "response.failed";
      if (tool_follows || terminal) {
        const char *phase = tool_follows ? "commentary" : "final_answer";
        for (auto &buffered : pending) {
          if (auto item = buffered.find("item");
              item != buffered.end() && item->value("type", Ordered()) == "message")
            (*item)["phase"] = phase;
          write(buffered);
        }
        pending.clear();
      }
    } else {
      write(payload);
    }
  }
  // Numbers the event and forwards it.
  void send(Ordered event) {
    event["sequence_number"] = sequence_number++;
    forward(std::move(event));
  }

  Ordered lifecycle(std::string_view type, Ordered response) {
    Ordered event = Ordered::object();
    event["type"] = std::string(type);
    event["response"] = std::move(response);
    event["sequence_number"] = -1;
    return event;
  }
  Ordered item_event(std::string_view type, std::int64_t output_index, Ordered item) {
    Ordered event = Ordered::object();
    event["item"] = std::move(item);
    event["output_index"] = output_index;
    event["sequence_number"] = -1;
    event["type"] = std::string(type);
    return event;
  }
  Ordered part_event(std::string_view type, const ItemState &item, Ordered part) {
    Ordered event = Ordered::object();
    event["content_index"] = 0;
    event["item_id"] = item.item_id;
    event["output_index"] = item.output_index;
    event["part"] = std::move(part);
    event["sequence_number"] = -1;
    event["type"] = std::string(type);
    return event;
  }
  Ordered summary_part_event(std::string_view type, const ItemState &item, Ordered part) {
    Ordered event = Ordered::object();
    event["item_id"] = item.item_id;
    event["output_index"] = item.output_index;
    event["part"] = std::move(part);
    event["sequence_number"] = -1;
    event["summary_index"] = 0;
    event["type"] = std::string(type);
    return event;
  }

  void open_reasoning() {
    reasoning = {true, "rs_" + uuid4_hex(), ++current_output_index, {}};
    Ordered item = Ordered::object();
    item["id"] = reasoning.item_id;
    item["summary"] = Ordered::array();
    item["type"] = "reasoning";
    item["content"] = Ordered::array();
    item["encrypted_content"] = Ordered();
    item["status"] = "in_progress";
    send(item_event("response.output_item.added", reasoning.output_index, std::move(item)));
    if (state.wants_summary)
      send(summary_part_event("response.reasoning_summary_part.added", reasoning,
                              Ordered{{"text", ""}, {"type", "summary_text"}}));
    else
      send(part_event("response.content_part.added", reasoning,
                      Ordered{{"text", ""}, {"type", "reasoning_text"}}));
  }
  void close_reasoning() {
    if (!reasoning.open) return;
    const std::string &text = reasoning.text;
    Ordered completed = reasoning_item(state, text, reasoning.item_id, "completed");
    if (state.wants_summary) {
      Ordered done = Ordered::object();
      done["item_id"] = reasoning.item_id;
      done["output_index"] = reasoning.output_index;
      done["sequence_number"] = -1;
      done["summary_index"] = 0;
      done["text"] = text;
      done["type"] = "response.reasoning_summary_text.done";
      send(std::move(done));
      send(summary_part_event("response.reasoning_summary_part.done", reasoning,
                              Ordered{{"text", text}, {"type", "summary_text"}}));
    } else {
      Ordered done = Ordered::object();
      done["content_index"] = 0;
      done["item_id"] = reasoning.item_id;
      done["output_index"] = reasoning.output_index;
      done["sequence_number"] = -1;
      done["text"] = text;
      done["type"] = "response.reasoning_text.done";
      send(std::move(done));
      send(part_event("response.content_part.done", reasoning,
                      Ordered{{"text", text}, {"type", "reasoning_text"}}));
    }
    send(item_event("response.output_item.done", reasoning.output_index, completed));
    emitted_items.push_back(std::move(completed));
    reasoning.open = false;
  }
  void open_message() {
    message = {true, "msg_" + uuid4_hex(), ++current_output_index, {}};
    send(item_event("response.output_item.added", message.output_index,
                    message_item(message.item_id, Ordered::array(), "in_progress", "final_answer")));
    send(part_event("response.content_part.added", message,
                    output_text_part("", Ordered())));
  }
  void close_message() {
    if (!message.open) return;
    const std::string &text = message.text;
    Ordered part = output_text_part(text, Ordered());
    Ordered completed = message_item(message.item_id, Ordered::array({part}), "completed",
                                     "final_answer");
    Ordered done = Ordered::object();
    done["content_index"] = 0;
    done["item_id"] = message.item_id;
    done["logprobs"] = Ordered::array();
    done["output_index"] = message.output_index;
    done["sequence_number"] = -1;
    done["text"] = text;
    done["type"] = "response.output_text.done";
    send(std::move(done));
    send(part_event("response.content_part.done", message, std::move(part)));
    send(item_event("response.output_item.done", message.output_index, completed));
    emitted_items.push_back(std::move(completed));
    message.open = false;
  }
  void close_call(std::size_t index) {
    auto found = calls.find(index);
    if (found == calls.end() || found->second.done) return;
    CallState &call = found->second;
    Ordered completed;
    if (call.custom) {
      std::string payload = responses::decode_custom_tool_input(call.arguments);
      // Deltas cannot be retracted: a payload that no longer extends what
      // was streamed defers to the streamed text.
      if (!payload.starts_with(call.payload)) payload = call.payload.empty() ? payload : call.payload;
      if (const std::string remainder = payload.substr(call.payload.size()); !remainder.empty()) {
        call.payload = payload;
        send(Ordered{{"delta", remainder}, {"item_id", call.item_id},
                     {"output_index", call.output_index}, {"sequence_number", -1},
                     {"type", "response.custom_tool_call_input.delta"}});
      }
      completed = custom_call_item(call.call_id, payload, call.name, call.item_id);
      send(Ordered{{"input", payload}, {"item_id", call.item_id},
                   {"output_index", call.output_index}, {"sequence_number", -1},
                   {"type", "response.custom_tool_call_input.done"}});
    } else {
      completed = function_call_item(call.arguments, call.call_id, call.name, call.item_id,
                                     "completed");
      send(Ordered{{"arguments", call.arguments}, {"item_id", call.item_id}, {"name", call.name},
                   {"output_index", call.output_index}, {"sequence_number", -1},
                   {"type", "response.function_call_arguments.done"}});
    }
    send(item_event("response.output_item.done", call.output_index, completed));
    emitted_items.push_back(std::move(completed));
    call.done = true;
  }
  void close_all_calls() {
    for (const auto index : call_order) close_call(index);
  }

  void emit_calls(const std::vector<OutputCall> &pieces) {
    if (!pieces.empty()) {
      close_reasoning();
      close_message();
      for (auto &item : emitted_items)
        if (item.value("type", Ordered()) == "message") item["phase"] = "commentary";
    }
    for (const auto &piece : pieces) {
      auto found = calls.find(piece.index);
      if (found == calls.end() || found->second.done) {
        // Close the other open calls first, so their output_item.done
        // precedes the next added.
        for (const auto index : call_order)
          if (index != piece.index) close_call(index);
        CallState fresh;
        fresh.custom = is_custom(state, piece.name);
        fresh.item_id = (fresh.custom ? "ctc_" : "fc_") + uuid4_hex().substr(0, 8);
        fresh.call_id = new_tool_call_id();
        fresh.output_index = ++current_output_index;
        fresh.name = piece.name;
        if (found == calls.end()) call_order.push_back(piece.index);
        calls[piece.index] = std::move(fresh);
        found = calls.find(piece.index);
      }
      CallState &call = found->second;
      if (!call.added) {
        call.added = true;
        send(item_event("response.output_item.added", call.output_index,
                        call.custom ? custom_call_item(call.call_id, "", call.name, call.item_id)
                                    : function_call_item("", call.call_id, call.name,
                                                         call.item_id, "in_progress")));
      }
      if (piece.arguments.empty()) continue;
      call.arguments += piece.arguments;
      if (call.custom) {
        // The payload is a JSON string inside the shim arguments: stream the
        // newly decodable suffix.
        const std::string decoded = responses::decode_custom_tool_input_prefix(call.arguments);
        if (decoded.starts_with(call.payload) && decoded.size() > call.payload.size()) {
          const std::string delta = decoded.substr(call.payload.size());
          call.payload = decoded;
          send(Ordered{{"delta", delta}, {"item_id", call.item_id},
                       {"output_index", call.output_index}, {"sequence_number", -1},
                       {"type", "response.custom_tool_call_input.delta"}});
        }
      } else {
        send(Ordered{{"delta", piece.arguments}, {"item_id", call.item_id},
                     {"output_index", call.output_index}, {"sequence_number", -1},
                     {"type", "response.function_call_arguments.delta"}});
      }
    }
  }

  void emit_text(const std::string &text) {
    if (text.empty()) return;
    // qwen3-coder separates adjacent calls with whitespace, which the
    // detector cannot tell from content: drop it while a call is open.
    const bool call_open = std::any_of(calls.begin(), calls.end(),
                                       [](const auto &entry) { return !entry.second.done; });
    if (call_open && text.find_first_not_of(" \t\n\r\f\v") == std::string::npos) return;
    close_reasoning();
    close_all_calls();
    if (!message.open) open_message();
    message.text += text;
    Ordered delta = Ordered::object();
    delta["content_index"] = 0;
    delta["delta"] = text;
    delta["item_id"] = message.item_id;
    delta["logprobs"] = Ordered::array();
    delta["output_index"] = message.output_index;
    delta["sequence_number"] = -1;
    delta["type"] = "response.output_text.delta";
    send(std::move(delta));
  }

  void step(const std::string &reasoning_text, const std::string &text,
            const std::vector<OutputCall> &pieces) {
    if (!reasoning_text.empty()) {
      close_message();
      if (!reasoning.open) open_reasoning();
      reasoning.text += reasoning_text;
      if (state.wants_summary) {
        Ordered delta = Ordered::object();
        delta["delta"] = reasoning_text;
        delta["item_id"] = reasoning.item_id;
        delta["output_index"] = reasoning.output_index;
        delta["sequence_number"] = -1;
        delta["summary_index"] = 0;
        delta["type"] = "response.reasoning_summary_text.delta";
        send(std::move(delta));
      } else {
        Ordered delta = Ordered::object();
        delta["content_index"] = 0;
        delta["delta"] = reasoning_text;
        delta["item_id"] = reasoning.item_id;
        delta["output_index"] = reasoning.output_index;
        delta["sequence_number"] = -1;
        delta["type"] = "response.reasoning_text.delta";
        send(std::move(delta));
      }
    }
    // Continuing arguments precede this chunk's text; a newly opened call
    // follows it.
    std::vector<OutputCall> continuing, opening;
    for (const auto &piece : pieces) {
      const auto found = calls.find(piece.index);
      (found != calls.end() && !found->second.done ? continuing : opening).push_back(piece);
    }
    emit_calls(continuing);
    emit_text(text);
    emit_calls(opening);
  }

  void end() {
    if (ended) return;
    ended = true;
    finish_sse_events(client);
  }
};

ResponsesStream::ResponsesStream(int client, const GenerationRequest &request, std::int64_t created)
    : impl_(std::make_unique<Impl>(client, request, created)) {}
ResponsesStream::~ResponsesStream() = default;

bool ResponsesStream::terminated() const noexcept { return impl_->ended; }

void ResponsesStream::begin() {
  for (const char *type : {"response.created", "response.in_progress"})
    impl_->send(impl_->lifecycle(type, response_object(impl_->state, impl_->created,
                                                        Ordered::array(), "in_progress",
                                                        Ordered(), Ordered())));
}

void ResponsesStream::step(ChatStreamOutput &output, const std::string &delta,
                           const std::vector<std::uint32_t> &emitted_ids,
                           const ChoiceOutput *final) {
  std::string reasoning, text;
  std::vector<OutputCall> pieces;
  const auto add_piece = [&](std::size_t index, const std::optional<std::string> &name,
                             const std::string &arguments) {
    // A piece without a name continues the call already open at its index.
    std::string call_name = name ? *name : std::string();
    if (!name)
      if (const auto found = impl_->calls.find(index); found != impl_->calls.end())
        call_name = found->second.name;
    pieces.push_back({index, std::move(call_name), arguments});
  };
  if (output.tokens) {
    const std::vector<std::uint32_t> &ids = final ? final->result.output_token_ids : emitted_ids;
    const std::size_t from = std::min(output.consumed_tokens, ids.size());
    const std::span<const std::uint32_t> new_ids(ids.data() + from, ids.size() - from);
    output.consumed_tokens = std::max(output.consumed_tokens, ids.size());
    const qvac_grid::ChatOutputDelta parsed =
        final ? output.tokens->finish(new_ids, chat_output_finish(final->finish),
                                      impl_->request.no_stop_trim)
              : output.tokens->feed(new_ids);
    reasoning = parsed.reasoning;
    text = parsed.content;
    for (const auto &piece : parsed.tool_calls) add_piece(piece.index, piece.name, piece.arguments);
  } else {
    qvac_grid::ParsedToolStreamDelta parsed = output.text->parse(delta);
    // finish_reason is sticky; the parsers flush once, never after an abort.
    if (final && final->finish.type != FinishInfo::Type::Abort) {
      qvac_grid::ParsedToolStreamDelta flushed = output.text->finish();
      parsed.reasoning_content += flushed.reasoning_content;
      parsed.content += flushed.content;
      for (auto &call : flushed.tool_calls) parsed.tool_calls.push_back(std::move(call));
    }
    reasoning = std::move(parsed.reasoning_content);
    text = std::move(parsed.content);
    for (const auto &piece : parsed.tool_calls) add_piece(piece.index, piece.name, piece.arguments);
  }
  if (impl_->state.parse_required_json) {
    // The JSON array streams no message text; its calls are parsed whole.
    impl_->required_buffer += text;
    text.clear();
    if (final && final->finish.type != FinishInfo::Type::Abort) {
      auto [content, calls] = parse_required_tool_json(std::move(impl_->required_buffer));
      text = std::move(content);
      pieces.insert(pieces.end(), calls.begin(), calls.end());
    }
  }
  impl_->step(reasoning, text, pieces);
}

void ResponsesStream::finish(const ChoiceOutput &final) {
  Impl &impl = *impl_;
  impl.close_reasoning();
  impl.close_message();
  impl.close_all_calls();
  const std::size_t prompt_tokens = impl.request.prompt_token_ids.size();
  const std::string_view status = status_from_finish(final.finish);
  Ordered response = response_object(
      impl.state, impl.created, impl.emitted_items, status,
      usage_object(prompt_tokens, final.completion_tokens, final.cached_tokens,
                   final.reasoning_tokens),
      error_from_finish(final.finish));
  impl.send(impl.lifecycle("response." + std::string(status), std::move(response)));
  impl.end();
}

void ResponsesStream::fail(std::string_view message) {
  Impl &impl = *impl_;
  if (impl.ended) return;
  Ordered error = Ordered::object();
  error["code"] = "server_error";
  error["message"] = std::string(message);
  impl.send(impl.lifecycle("response.failed",
                           response_object(impl.state, impl.created, Ordered::array(), "failed",
                                           Ordered(), std::move(error))));
  impl.end();
}

}  // namespace qvac_grid::http
