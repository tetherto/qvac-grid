#pragma once

// DeepSeek V4 chat serving: the deepseek-recipe chat encoding adapter
// (chat_encoding_spec "dsv4"). Prompts are rendered and encoded, and with
// --reasoning-parser deepseek-v4 or --tool-call-parser deepseekv4 output is
// parsed by token id, through the deepseek-recipe port (deepseek_recipe.h).
// These parsers (deepseek-v41 / deepseekv41 for V4.1) are the defaults;
// `--reasoning-parser none --tool-call-parser none` serves raw output.

#include "qvac_grid/model_executor/serving_model_adapter.h"
#include "qvac_grid/models/deepseek_v4/deepseek_recipe.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/utils/python_json.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

namespace detail {

// The DeepSeek V4 chat request's validation and knobs, resolved before the
// encoder runs.
namespace deepseek_v4_chat {

using namespace qvac_grid::http_json;

// Chat message content validation, media parts included (the model is
// text-only).
inline void validate_deepseek_chat_content(const qvac_grid::json::Value &content,
                                           std::string_view role,bool image_support=false) {
  if (content.is_null() || content.is_string())
    return;
  if (!content.is_array())
    throw std::invalid_argument(
        "message content must be a string or a list of content parts");
  for (const auto &part_value : content.array()) {
    if (!part_value.is_object())
      throw std::invalid_argument("chat content parts must be objects");
    const auto &part = part_value.object();
    const auto *type_value = optional(part, "type");
    if (type_value == nullptr || !type_value->is_string())
      throw std::invalid_argument("chat content part type must be a string");
    const std::string &type = type_value->string();
    if (type == "text") {
      const auto *text = optional(part, "text");
      if (text == nullptr || !text->is_string())
        throw std::invalid_argument("text content part requires a string text");
    } else if (type == "thinking" || type == "reasoning") {
      if (role != "assistant")
        throw std::invalid_argument(
            "thinking content parts are only valid in assistant messages");
      const auto *thinking = optional(part, "thinking");
      const auto *text = optional(part, "text");
      const bool has_thinking = thinking != nullptr && !thinking->is_null();
      const bool has_text = text != nullptr && !text->is_null();
      if (has_thinking == has_text ||
          (has_thinking && !thinking->is_string()) || (has_text && !text->is_string()))
        throw std::invalid_argument(
            "thinking content part requires exactly one of thinking or text");
    } else if(type=="image_url" && image_support) {
      const auto* image=optional(part,"image_url");
      if(!image || !image->is_object() || !optional(image->object(),"url") ||
         !image->object().at("url").is_string())
        throw std::invalid_argument("image_url content requires a string URL");
    } else if (type == "image_url" || type == "video_url" ||
               type == "audio_url" || type == "input_audio") {
      // input_audio is reported as an audio_url part.
      throw std::invalid_argument(
          "Model only supports text input; received unsupported content type '" +
          (type == "input_audio" ? std::string("audio_url") : type) + "'.");
    } else if (type == "tool_reference") {
      const auto *name = optional(part, "name");
      if (name == nullptr || !name->is_string())
        throw std::invalid_argument("tool_reference content part requires a string name");
    } else {
      throw std::invalid_argument("unsupported chat content part: " + type);
    }
  }
}

// Message validation: roles, content and the typed history fields.
// Everything else is deepseek-recipe's to accept or reject.
inline void validate_deepseek_chat_messages(const qvac_grid::json::Value &value,bool image_support=false) {
  if (!value.is_array() || value.array().empty())
    throw std::invalid_argument("Messages cannot be empty.");
  static constexpr std::string_view kGenericRoles[] = {
      "system", "assistant", "tool", "function", "developer", "latest_reminder", "root"};
  for (const auto &item_value : value.array()) {
    if (!item_value.is_object())
      throw std::invalid_argument("chat messages must be objects");
    const auto &item = item_value.object();
    const auto *role_value = optional(item, "role");
    if (role_value == nullptr || !role_value->is_string())
      throw std::invalid_argument("'role' must be a string");
    std::string role = role_value->string();
    if (role != "user") {
      role = lowercase_ascii(role);
      if (std::find(std::begin(kGenericRoles), std::end(kGenericRoles), role) ==
          std::end(kGenericRoles))
        throw std::invalid_argument(
            "'role' must be one of 'system', 'assistant', 'tool', 'function', "
            "'developer', 'latest_reminder', 'root' (case-insensitive).");
    }
    const auto *content = optional(item, "content");
    if (role == "user" && (content == nullptr || content->is_null()))
      throw std::invalid_argument("user message content is required");
    if (content != nullptr)
      validate_deepseek_chat_content(*content, role,image_support);
    if (role == "user")
      continue;
    for (const std::string_view key : {"reasoning_content", "tool_call_id", "name"})
      if (const auto *field = optional(item, key);
          field != nullptr && !field->is_null() && !field->is_string())
        throw std::invalid_argument(std::string(key) + " must be a string");
    if (const auto *prefix = optional(item, "prefix");
        prefix != nullptr && !prefix->is_null() && !prefix->is_boolean())
      throw std::invalid_argument("prefix must be a boolean");
    if (const auto *tool_calls = optional(item, "tool_calls");
        tool_calls != nullptr && !tool_calls->is_null()) {
      if (!tool_calls->is_array())
        throw std::invalid_argument("tool_calls must be a list");
      for (const auto &call_value : tool_calls->array()) {
        if (!call_value.is_object())
          throw std::invalid_argument("tool calls must be objects");
        const auto &call = call_value.object();
        if (const auto *type = optional(call, "type");
            type != nullptr && (!type->is_string() || type->string() != "function"))
          throw std::invalid_argument("only function tool-call history is supported");
        if (const auto *id = optional(call, "id");
            id != nullptr && !id->is_null() && !id->is_string())
          throw std::invalid_argument("tool call id must be a string");
        const auto *function_value = optional(call, "function");
        if (function_value == nullptr || !function_value->is_object())
          throw std::invalid_argument("tool call requires a function object");
        const auto &function = function_value->object();
        if (const auto *name = optional(function, "name");
            name != nullptr && !name->is_null() && !name->is_string())
          throw std::invalid_argument("tool call function name must be a string");
        if (const auto *arguments = optional(function, "arguments");
            arguments != nullptr && !arguments->is_null() && !arguments->is_string() &&
            !arguments->is_object())
          throw std::invalid_argument(
              "tool call function arguments must be a string or an object");
      }
    }
  }
}

// The request's thinking knobs and its pydantic-validated reasoning_effort.
struct DeepseekChatKnobs {
  // Prompt thinking mode: chat_template_kwargs.get("thinking",
  // SGLANG_DEFAULT_THINKING), truthy. V4.1 follows its chat template where
  // the request and the variable are silent: enable_thinking stands in for a
  // missing thinking, and the model thinks by default.
  bool thinking = false;
  // Reasoning mode (no jinja template, so the detector's reasoning default
  // "explicit_thinking" applies): chat_template_kwargs.get("thinking") is
  // True after reasoning_effort / reasoning.enabled populated it when absent.
  // Drives require_reasoning; SGLANG_DEFAULT_THINKING does not participate.
  bool thinking_mode = false;
  // The request's reasoning_effort after validation: a tier name, a float in
  // [0, 0.99], or null.
  qvac_grid::deepseek_recipe::Json reasoning_effort;
};

// Validates reasoning_effort, normalizes the reasoning inputs and resolves
// the thinking knobs (chat_template_kwargs.thinking, SGLANG_DEFAULT_THINKING).
// `template_toggles` applies the V4.1 chat template's toggle rules.
inline DeepseekChatKnobs
resolve_deepseek_chat_knobs(const qvac_grid::json::Value::Object &root,
                            bool template_toggles = false) {
  using qvac_grid::deepseek_recipe::Json;
  static constexpr std::string_view kTiers[] = {
      "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max"};
  const auto is_tier = [](const std::string &text) {
    return std::find(std::begin(kTiers), std::end(kTiers), text) !=
           std::end(kTiers);
  };
  // Python float(text), restricted to what a reasoning_effort float accepts.
  const auto parse_effort_float = [](const std::string &text,
                                     double &out) -> bool {
    const std::string_view trimmed = qvac_grid::detail::python_strip(text);
    if (trimmed.empty())
      return false;
    std::string owned(trimmed);
    owned.erase(std::remove(owned.begin(), owned.end(), '_'), owned.end());
    char *end = nullptr;
    errno = 0;
    out = std::strtod(owned.c_str(), &end);
    return end == owned.c_str() + owned.size() && errno == 0;
  };
  const auto check_effort_range = [](double value) {
    if (!std::isfinite(value) || value < 0.0 || value > 0.99)
      throw std::invalid_argument(
          "reasoning_effort must be a known level or a float in [0.0, 0.99]");
  };
  Json effort;
  const auto assign_effort = [&](const qvac_grid::json::Value &value, bool nested) {
    if (value.is_boolean()) {
      throw std::invalid_argument(nested
                                      ? "invalid reasoning effort: boolean"
                                      : "reasoning_effort must not be a boolean");
    }
    if (value.is_string()) {
      if (is_tier(value.string())) {
        effort = Json::string(value.string());
        return;
      }
      double parsed = 0.0;
      if (!parse_effort_float(value.string(), parsed))
        throw std::invalid_argument("invalid reasoning effort: '" +
                                    value.string() + "'");
      check_effort_range(parsed);
      effort = Json::floating(parsed);
      return;
    }
    if (value.is_number()) {
      check_effort_range(value.number());
      effort = Json::floating(value.number());
      return;
    }
    throw std::invalid_argument("invalid reasoning effort");
  };
  if (const auto *value = optional(root, "reasoning_effort");
      value != nullptr && !value->is_null())
    assign_effort(*value, false);
  std::optional<bool> derived_thinking;
  if (const auto *reasoning = optional(root, "reasoning");
      reasoning != nullptr && reasoning->is_object()) {
    const auto &fields = reasoning->object();
    const auto *nested = optional(fields, "effort");
    if (nested == nullptr || nested->is_null())
      nested = optional(fields, "reasoning_effort");
    if (nested != nullptr && !nested->is_null())
      assign_effort(*nested, true);
    const auto *enabled = optional(fields, "enabled");
    if (enabled == nullptr || enabled->is_null())
      enabled = optional(fields, "enable");
    if (enabled != nullptr && !enabled->is_null()) {
      bool on = false;
      if (enabled->is_string()) {
        const std::string text = lowercase_ascii(
            std::string(qvac_grid::detail::python_strip(enabled->string())));
        on = text == "1" || text == "true" || text == "yes" || text == "y" ||
             text == "on";
      } else {
        on = json_truthy(*enabled);
      }
      if (on)
        derived_thinking = true;
      else if (template_toggles)
        // Thinking is the default there, so a request that disables
        // reasoning has to say so.
        derived_thinking = false;
    }
  }
  if (!effort.is_null())
    derived_thinking = !(effort.is_string() && effort.as_string() == "none");

  std::optional<bool> kwargs_thinking;
  bool kwargs_thinking_is_true = false;
  if (const auto *kwargs = optional(root, "chat_template_kwargs");
      kwargs != nullptr && kwargs->is_object()) {
    const auto *thinking = optional(kwargs->object(), "thinking");
    if (template_toggles) {
      // The template reads a null toggle as not given, and enable_thinking
      // when thinking is not given.
      if (thinking != nullptr && thinking->is_null())
        thinking = nullptr;
      if (thinking == nullptr) {
        thinking = optional(kwargs->object(), "enable_thinking");
        if (thinking != nullptr && thinking->is_null())
          thinking = nullptr;
      }
      // The effort the template sees is the kwargs one when it is set.
      if (const auto *kwargs_effort = optional(kwargs->object(), "reasoning_effort");
          kwargs_effort != nullptr && !kwargs_effort->is_null())
        derived_thinking =
            !(kwargs_effort->is_string() && kwargs_effort->string() == "none");
    }
    if (thinking != nullptr) {
      kwargs_thinking = json_truthy(*thinking);
      kwargs_thinking_is_true = thinking->is_boolean() && thinking->boolean();
    }
  }

  DeepseekChatKnobs knobs;
  // normalize_reasoning_inputs uses setdefault: an explicit kwargs key wins
  // over the effort-derived value, then `.get("thinking") is True`.
  knobs.thinking_mode = kwargs_thinking ? kwargs_thinking_is_true
                                        : derived_thinking.value_or(false);
  if (kwargs_thinking) {
    knobs.thinking = *kwargs_thinking;
  } else if (derived_thinking) {
    knobs.thinking = *derived_thinking;
  } else if (const char *env = std::getenv("SGLANG_DEFAULT_THINKING");
             env != nullptr && *env != '\0') {
    const std::string text = lowercase_ascii(env);
    if (text == "true" || text == "1" || text == "yes" || text == "y")
      knobs.thinking = true;
    else if (text != "false" && text != "0" && text != "no" && text != "n")
      throw std::invalid_argument(
          "SGLANG_DEFAULT_THINKING is not a valid boolean value");
  } else if (template_toggles) {
    // The template's default mode; reasoning is required with it.
    knobs.thinking = true;
    knobs.thinking_mode = true;
  }
  knobs.reasoning_effort = std::move(effort);
  return knobs;
}

}  // namespace deepseek_v4_chat

class DeepseekV4ServingModelAdapter : public ServingModelAdapter {
 public:
  // SGLANG_DSV4_REASONING_EFFORT is the default effort, checked here at
  // startup so a default that cannot be rendered fails the server.
  explicit DeepseekV4ServingModelAdapter(
      std::string architecture,
      const std::filesystem::path &model_directory = {},
      deepseek_recipe::ModelVersion version = deepseek_recipe::ModelVersion::V4);

  // The startup warmup request is replayed for this model: with DSpark its
  // decode rounds advance the draft noise counter (DSparkDraftNoise::offset)
  // the first served request draws from, and its prompt stays in the radix
  // cache.
  [[nodiscard]] bool replays_server_warmup() const noexcept override {
    return true;
  }
  [[nodiscard]] std::string_view architecture() const noexcept override {
    return architecture_;
  }

  // DeepSeek V4 prompts are encoded by process_chat_request; there is no
  // message-list template to render.
  [[nodiscard]] std::string render_chat(
      const std::vector<ChatMessage>& messages,
      const ChatTemplateOptions& options) const override;

  // Encodes the messages with the dsv4 recipe, and creates the output parser
  // when the DeepSeek parsers are configured.
  [[nodiscard]] std::optional<ProcessedChatRequest>
  process_chat_request(const ChatRequestView& request) const override;
  [[nodiscard]] virtual bool supports_image_chat() const noexcept {return false;}

  // The DeepSeek parsers cannot be mixed with other parsers.
  void validate_parsers(std::string_view reasoning_parser,
                        std::string_view tool_call_parser) const override;

  // The server default effort (SGLANG_DSV4_REASONING_EFFORT), null if unset.
  [[nodiscard]] const deepseek_recipe::Json &default_effort() const noexcept {
    return default_effort_;
  }

 private:
  std::string architecture_;
  deepseek_recipe::ModelVersion version_;
  std::string_view reasoning_name() const noexcept {
    return version_==deepseek_recipe::ModelVersion::V41?"deepseek-v41":"deepseek-v4";
  }
  std::string_view tools_name() const noexcept {
    return version_==deepseek_recipe::ModelVersion::V41?"deepseekv41":"deepseekv4";
  }
  deepseek_recipe::Json default_effort_;
};

} // namespace detail

} // namespace qvac_grid
