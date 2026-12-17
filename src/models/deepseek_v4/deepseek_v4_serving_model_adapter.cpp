// DeepSeek V4 chat serving glue: the deepseek-recipe chat encoding adapter
// (chat_encoding_spec "dsv4") together with the chat-serving steps that
// decide what it is handed: message processing, template application,
// request conversion, and whether thinking and tool-call parsing are active.

#include "qvac_grid/models/deepseek_v4/deepseek_v4_serving_model_adapter.h"

#include <regex>

namespace qvac_grid::detail {
namespace {

using deepseek_recipe::Json;

constexpr std::string_view kTiers[] = {"none", "minimal", "low", "medium",
                                       "high", "xhigh", "ultra", "max"};

// A numeric string effort ("30", "0.3") as the number it spells.
Json numeric_effort(Json effort) {
  if (!effort.is_string()) return effort;
  const std::string stripped(python_strip(effort.as_string()));
  static const std::regex kNumeric(R"(\d+(\.\d+)?)");
  if (!std::regex_match(stripped, kNumeric)) return effort;
  if (effort.as_string().find('.') != std::string::npos)
    return Json::floating(std::strtod(stripped.c_str(), nullptr));
  try {
    return Json::unsigned_integer(std::stoull(stripped));
  } catch (const std::out_of_range &) {
    return Json::floating(std::strtod(stripped.c_str(), nullptr));
  }
}

int effort_budget(const Json& effort) {
  if(effort.is_bool())throw std::invalid_argument("reasoning_effort must not be a boolean");
  const auto value=effort.as_float();
  if(effort.kind()==Json::Kind::Float && value>=0 && value<=.99)
    return std::max(1,static_cast<int>(std::nearbyint(value*100)));
  if(effort.kind()!=Json::Kind::Float && value>=1 && value<=100)return static_cast<int>(value);
  throw std::invalid_argument("reasoning_effort=" + deepseek_recipe::python_repr(effort) +
      " is outside the integer budget [1, 100] and the float range [0, 0.99]");
}

[[noreturn]] void not_a_named_tier(const Json &effort) {
  throw std::invalid_argument("DeepSeek-V4 reasoning_effort must be a named tier, got " +
                              deepseek_recipe::python_repr(effort));
}

std::string python_optional_repr(std::string_view name) {
  return name.empty() ? "None" : "'" + std::string(name) + "'";
}

// One message as sent to the encoder: null content becomes empty and generic
// roles are lowercased.
Json wire_message(const Json &message) {
  Json out = message;
  if (Json *role = out.find("role"); role != nullptr && role->is_string() &&
                                     role->as_string() != "user")
    *role = Json::string(http_json::lowercase_ascii(role->as_string()));
  const Json *content = out.find("content");
  if (content == nullptr || content->is_null()) out.set("content", Json::string(""));
  return out;
}

// The trailing text turn, without its tool calls.
std::optional<Json> trailing_assistant_turn(const std::vector<Json> &messages) {
  if (messages.empty()) return std::nullopt;
  const Json &last = messages.back();
  const Json *role = last.find("role");
  const Json *content = last.find("content");
  if (role == nullptr || !role->is_string() || role->as_string() != "assistant" ||
      content == nullptr || !content->is_string())
    return std::nullopt;
  Json turn = last;
  turn.erase("tool_calls");
  return turn;
}

// One tool with its null values removed: the function keys as the client
// sent them.
Json tool_dump(const Json &tool) {
  std::vector<Json::Member> function;
  if (const Json *sent = tool.find("function"); sent != nullptr && sent->is_object())
    for (const auto &[key, value] : sent->as_object())
      if ((key == "description" || key == "name" || key == "parameters" || key == "strict" ||
           key == "defer_loading") &&
          !value.is_null())
        function.emplace_back(key, value);
  std::vector<Json::Member> out;
  const Json *type = tool.find("type");
  out.emplace_back("type", type != nullptr && !type->is_null() ? *type : Json::string("function"));
  out.emplace_back("function", Json::object(std::move(function)));
  if (const Json *defer = tool.find("defer_loading"); defer != nullptr && !defer->is_null())
    out.emplace_back("defer_loading", *defer);
  return Json::object(std::move(out));
}

std::string tool_name(const Json &tool) {
  const Json *function = tool.find("function");
  const Json *name = function != nullptr ? function->find("name") : nullptr;
  return name != nullptr && name->is_string() ? name->as_string() : std::string();
}

class RecipeChatOutputParser final : public ChatTokenOutputParser {
public:
  RecipeChatOutputParser(const Tokenizer &tokenizer,
                         const deepseek_recipe::DeepSeekRecipeOutputParser::Options &options)
      : parser_(tokenizer, options) {}

  ChatOutputDelta feed(std::span<const std::uint32_t> token_ids) override {
    return convert(parser_.feed(token_ids));
  }
  ChatOutputDelta finish(std::span<const std::uint32_t> token_ids, const ChatOutputFinish &finish,
                         bool keep_matched_stop) override {
    deepseek_recipe::FinishReason reason;
    reason.type = finish.type == ChatOutputFinish::Type::Stop
                      ? deepseek_recipe::FinishReason::Type::Stop
                  : finish.type == ChatOutputFinish::Type::Length
                      ? deepseek_recipe::FinishReason::Type::Length
                      : deepseek_recipe::FinishReason::Type::Abort;
    reason.matched_token = finish.matched_token;
    reason.matched_string = finish.matched_string;
    return convert(parser_.finish(token_ids, reason, keep_matched_stop));
  }

private:
  static ChatOutputDelta convert(deepseek_recipe::OutputDelta delta) {
    ChatOutputDelta out{std::move(delta.reasoning), std::move(delta.content), {}};
    for (auto &call : delta.tool_calls)
      out.tool_calls.push_back({call.index, std::move(call.name), std::move(call.arguments)});
    return out;
  }

  deepseek_recipe::DeepSeekRecipeOutputParser parser_;
};

}  // namespace

DeepseekV4ServingModelAdapter::DeepseekV4ServingModelAdapter(
    std::string architecture, const std::filesystem::path & /*model_directory*/,deepseek_recipe::ModelVersion version)
    : architecture_(std::move(architecture)),version_(version) {
  const char *env = std::getenv(version_==deepseek_recipe::ModelVersion::V41?"SGLANG_DSV41_REASONING_EFFORT":"SGLANG_DSV4_REASONING_EFFORT");
  const std::string raw(python_strip(env != nullptr ? env : ""));
  if (raw.empty()) return;
  // The default is checked at startup, so a default that cannot be rendered
  // fails the server, not requests.
  default_effort_ = numeric_effort(Json::string(env));
  if (!default_effort_.is_string()) {
    if(version_==deepseek_recipe::ModelVersion::V41) {(void)effort_budget(default_effort_);return;}
    not_a_named_tier(default_effort_);
  }
  if (std::find(std::begin(kTiers), std::end(kTiers), default_effort_.as_string()) ==
      std::end(kTiers))
    throw std::invalid_argument(
        "invalid request body: unknown variant `" + default_effort_.as_string() +
        "`, expected one of `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `ultra`, `max`");
}

std::string DeepseekV4ServingModelAdapter::render_chat(const std::vector<ChatMessage> &,
                                                       const ChatTemplateOptions &) const {
  throw std::logic_error(
      "DeepSeek V4 prompts are encoded from the chat request (process_chat_request) by the "
      "deepseek-recipe encoder");
}

void DeepseekV4ServingModelAdapter::validate_parsers(std::string_view reasoning_parser,
                                                     std::string_view tool_call_parser) const {
  const bool token_output =
      reasoning_parser == reasoning_name() || tool_call_parser == tools_name();
  if (token_output && ((!reasoning_parser.empty() && reasoning_parser != reasoning_name()) ||
                       (!tool_call_parser.empty() && tool_call_parser != tools_name())))
    throw std::invalid_argument("--reasoning-parser "+std::string(reasoning_name())+" and --tool-call-parser " +
                                std::string(tools_name())+" cannot be mixed with other parsers, got " +
                                python_optional_repr(reasoning_parser) + " and " +
                                python_optional_repr(tool_call_parser));
}

std::optional<ProcessedChatRequest>
DeepseekV4ServingModelAdapter::process_chat_request(const ChatRequestView &request) const {
  using namespace deepseek_v4_chat;
  if (request.tokenizer == nullptr)
    throw std::logic_error("the DeepSeek V4 chat encoder needs the checkpoint tokenizer");
  const auto &root = *request.root;
  const auto *messages_value = optional(root, "messages");
  if (messages_value == nullptr)
    throw std::invalid_argument("messages are missing from the request");
  validate_deepseek_chat_messages(*messages_value,supports_image_chat());
  const DeepseekChatKnobs knobs =
      resolve_deepseek_chat_knobs(root, version_ == deepseek_recipe::ModelVersion::V41);
  // The request as python json values, member order kept.
  const Json wire = deepseek_recipe::parse_python_json(request.raw_body);

  // chat_template_kwargs.reasoning_effort replaces request.reasoning_effort,
  // whatever its type.
  Json effort = knobs.reasoning_effort;
  if (const Json *kwargs = wire.find("chat_template_kwargs"); kwargs != nullptr && kwargs->is_object())
    if (const Json *kwargs_effort = kwargs->find("reasoning_effort");
        kwargs_effort != nullptr && !kwargs_effort->is_null())
      effort = *kwargs_effort;

  // encode_messages: the wire messages, null content as "", the trailing
  // assistant turn re-sent as a user turn or continued.
  std::vector<Json> wire_messages;
  for (const Json &message : wire.find("messages")->as_array())
    wire_messages.push_back(wire_message(message));
  const bool continue_final = optional_bool(root, "continue_final_message", false);
  bool continue_body = continue_final;
  std::optional<std::string> task_prefix;
  if (const auto last = trailing_assistant_turn(wire_messages)) {
    if (!continue_final) {
      wire_messages.back() = Json::object(
          {{"role", Json::string("user")}, {"content", *last->find("content")}});
    } else if (!request.task.empty()) {
      // A task renders its own tail, so the prefix follows it.
      task_prefix = last->find("content")->as_string();
      wire_messages.pop_back();
      continue_body = false;
    } else {
      wire_messages.back() = *last;
    }
  }
  Json body = Json::object({{"messages", Json::array(wire_messages)},
                            {"thinking", Json::boolean(knobs.thinking)},
                            {"continue_final_message", Json::boolean(continue_body)}});
  if (const Json *format = wire.find("response_format"); format != nullptr && !format->is_null())
    body.set("response_format", *format);

  // The request tools reach the encoder when the request has effective tools
  // and tool_choice is not "none"; a named choice keeps only that tool.
  const Json *tools_value = wire.find("tools");
  const std::vector<Json> request_tools =
      tools_value != nullptr && tools_value->is_array() ? tools_value->as_array()
                                                        : std::vector<Json>{};
  bool message_tools = false;
  for (const Json &message : wire.find("messages")->as_array()) {
    const Json *role = message.find("role");
    const Json *tools = message.find("tools");
    if (role != nullptr && role->is_string() && tools != nullptr && tools->is_array() &&
        !tools->as_array().empty()) {
      const std::string name = http_json::lowercase_ascii(role->as_string());
      message_tools = message_tools || name == "system" || name == "developer" || name == "root";
    }
  }
  const bool effective_tools = !request_tools.empty() || message_tools;
  const Json *choice = wire.find("tool_choice");
  const bool choice_none = choice != nullptr && choice->is_string() && choice->as_string() == "none";
  std::optional<std::vector<Json>> tools;
  if (effective_tools && !choice_none) {
    if (choice != nullptr && choice->is_object()) {
      const Json *function = choice->find("function");
      const Json *name = function != nullptr ? function->find("name") : nullptr;
      std::vector<Json> named;
      for (const Json &tool : request_tools)
        if (name != nullptr && name->is_string() && tool_name(tool) == name->as_string())
          named.push_back(tool_dump(tool));
      if (!named.empty()) tools = std::move(named);
    } else if (!request_tools.empty()) {
      std::vector<Json> all;
      for (const Json &tool : request_tools) all.push_back(tool_dump(tool));
      tools = std::move(all);
    }
  }
  if (tools) {
    body.set("tools", Json::array(*tools));
    if (choice != nullptr && !choice->is_null()) body.set("tool_choice", *choice);
  }

  const deepseek_recipe::DeepSeekRecipe recipe(*request.tokenizer,version_);
  ProcessedChatRequest processed;
  // A request carrying input_ids skips prompt encoding.
  const auto *input_ids = optional(root, "input_ids");
  if (input_ids != nullptr && !input_ids->is_null()) {
    processed.prompt_token_ids.emplace();
  } else {
    // A numeric effort is V4.1's budget, which V4 refuses; "none" and no
    // effort take the server default.
    effort = numeric_effort(std::move(effort));
    if (effort.is_null() || (effort.is_string() && effort.as_string() == "none"))
      effort = default_effort_;
    std::optional<int> budget;
    if (!effort.is_null() && !effort.is_string()) {
      if(version_!=deepseek_recipe::ModelVersion::V41)not_a_named_tier(effort);
      budget=effort_budget(effort);
    }
    if (effort.is_string()) body.set("reasoning_effort", effort);
    std::vector<std::uint32_t> ids = recipe.encode(body, request.task, &processed.prompt_text,budget);
    if (task_prefix && !task_prefix->empty()) {
      const auto prefix_ids = recipe.encode_text(*task_prefix);
      ids.insert(ids.end(), prefix_ids.begin(), prefix_ids.end());
    }
    processed.prompt_token_ids = std::move(ids);
  }
  processed.options.enable_thinking = knobs.thinking;
  processed.reasoning_effort =
      effort.is_string() ? effort.as_string() : std::string();
  // require_reasoning = thinking_mode; the reasoning parser is forced by the
  // same value.
  processed.require_reasoning = knobs.thinking_mode;
  processed.force_reasoning = knobs.thinking_mode;

  // The recipe parses the output once a DeepSeek parser is configured.
  if (request.reasoning_parser == reasoning_name() || request.tool_call_parser == tools_name()) {
    std::optional<Json> continued;
    if (continue_final) {
      std::vector<Json> last;
      if (!wire.find("messages")->as_array().empty())
        last.push_back(wire_message(wire.find("messages")->as_array().back()));
      continued = trailing_assistant_turn(last);
    }
    deepseek_recipe::DeepSeekRecipeOutputParser::Options options;
    options.thinking_stage =
        recipe.parse_start(knobs.thinking, request.task, continued ? &*continued : nullptr);
    options.parse_tool_calls = request.task.empty() && !request.tool_call_parser.empty() &&
                               effective_tools && !choice_none;
    if (const Json *format = wire.find("response_format"); format != nullptr && format->is_object())
      if (const Json *type = format->find("type"); type != nullptr && type->is_string())
        options.parse_json_output =
            type->as_string() == "json_object" || type->as_string() == "json_schema";
    options.separate_reasoning =
        !request.reasoning_parser.empty() && optional_bool(root, "separate_reasoning", true);
    options.stream_reasoning = optional_bool(root, "stream_reasoning", true);
    if (const auto *stop = optional(root, "stop"); stop != nullptr && !stop->is_null()) {
      if (stop->is_string())
        options.stop.push_back(stop->string());
      else if (stop->is_array())
        for (const auto &item : stop->array())
          if (item.is_string()) options.stop.push_back(item.string());
    }
    const Tokenizer *tokenizer = request.tokenizer;
    processed.output_parser = [tokenizer, options]() -> std::unique_ptr<ChatTokenOutputParser> {
      return std::make_unique<RecipeChatOutputParser>(*tokenizer, options);
    };
  }
  return processed;
}

}  // namespace qvac_grid::detail
