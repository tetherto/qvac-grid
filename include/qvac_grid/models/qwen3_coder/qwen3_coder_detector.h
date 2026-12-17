#pragma once

// The "qwen3_coder" tool-call parser: <tool_call><function=NAME><parameter=KEY>
// XML tool calls.

#include "qvac_grid/function_call/base_format_detector.h"
#include "qvac_grid/entrypoints/http_json.h"
#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/utils/python_json.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

// One-shot qwen3_coder tool-call parse, including the end-of-generation
// fallback for a function or parameter whose closing tag was truncated by the
// output-token limit.
inline ParsedAssistantOutput
parse_qwen_tool_calls(std::string_view text,
                      const std::vector<FunctionTool> &tools) {
  const std::size_t first_call = text.find("<tool_call>");
  if (first_call == std::string_view::npos)
    return {std::string(text), {}, {}};
  ParsedAssistantOutput output{std::string(text.substr(0, first_call)), {}, {}};

  std::vector<ParsedToolCall> calls;
  std::size_t cursor = first_call;
  while (cursor < text.size()) {
    const std::size_t call_begin = text.find("<tool_call>", cursor);
    if (call_begin == std::string_view::npos)
      break;
    const std::size_t found_call_end = text.find("</tool_call>", call_begin);
    const std::size_t call_end =
        found_call_end == std::string_view::npos ? text.size() : found_call_end;
    const std::size_t function_begin = text.find("<function=", call_begin + 11);
    if (function_begin == std::string_view::npos || function_begin > call_end)
      return output;
    const std::size_t name_end = text.find('>', function_begin + 10);
    if (name_end == std::string_view::npos || name_end > call_end)
      return output;
    const std::size_t found_function_end = text.find("</function>", name_end);
    const std::size_t function_end =
        found_function_end == std::string_view::npos ? call_end
                                                     : found_function_end;
    if (function_end > call_end)
      return output;

    const std::string name(detail::trim_ascii(
        text.substr(function_begin + 10, name_end - (function_begin + 10))));
    if (name.empty())
      return output;
    const FunctionTool *definition = nullptr;
    for (const auto &tool : tools)
      if (tool.name == name) {
        definition = &tool;
        break;
      }

    std::string arguments = "{";
    bool first_argument = true;
    std::size_t parameter_cursor = name_end + 1;
    while (parameter_cursor < function_end) {
      const std::size_t parameter_begin =
          text.find("<parameter=", parameter_cursor);
      if (parameter_begin == std::string_view::npos ||
          parameter_begin >= function_end)
        break;
      const std::size_t parameter_name_end =
          text.find('>', parameter_begin + 11);
      if (parameter_name_end == std::string_view::npos ||
          parameter_name_end >= function_end)
        return output;
      const std::size_t found_parameter_end =
          text.find("</parameter>", parameter_name_end + 1);
      const std::size_t next_parameter =
          text.find("<parameter=", parameter_name_end + 1);
      std::size_t parameter_end = function_end;
      if (found_parameter_end != std::string_view::npos &&
          found_parameter_end < parameter_end)
        parameter_end = found_parameter_end;
      if (next_parameter != std::string_view::npos &&
          next_parameter < parameter_end)
        parameter_end = next_parameter;
      const std::string parameter_name(detail::trim_ascii(text.substr(
          parameter_begin + 11, parameter_name_end - (parameter_begin + 11))));
      if (parameter_name.empty())
        return output;
      std::string_view type = "string";
      if (definition != nullptr) {
        const auto found = definition->parameter_types.find(parameter_name);
        if (found != definition->parameter_types.end())
          type = found->second;
      }
      if (!first_argument)
        arguments.push_back(',');
      first_argument = false;
      arguments += detail::quote_json(parameter_name);
      arguments.push_back(':');
      arguments += detail::encode_tool_parameter(
          text.substr(parameter_name_end + 1,
                      parameter_end - (parameter_name_end + 1)),
          type);
      parameter_cursor = parameter_end == found_parameter_end
                             ? parameter_end + 12
                             : parameter_end;
    }
    arguments.push_back('}');
    // json.dumps(parsed_params, ensure_ascii=False): ", " / ": " separators,
    // and a repeated parameter keeps its first position with its last value.
    calls.push_back({name, detail::PythonJsonRoundTrip::normalize(arguments)});
    cursor =
        found_call_end == std::string_view::npos ? text.size() : call_end + 12;
  }
  if (calls.empty())
    return output;
  output.tool_calls = std::move(calls);
  return output;
}

// Streaming qwen3_coder tool-call parser. Partial XML tags stay buffered
// across token boundaries; ordinary text is released as soon as it cannot be
// the prefix of a tool marker.
class QwenToolCallStreamParser final : public ToolCallStreamParser {
public:
  explicit QwenToolCallStreamParser(std::vector<FunctionTool> tools)
      : tools_(std::move(tools)) {}

  [[nodiscard]] ParsedToolStreamDelta parse(std::string_view new_text) {
    buffer_.append(new_text);
    ParsedToolStreamDelta result;
    while (parsed_position_ < buffer_.size()) {
      const std::string_view current(buffer_.data() + parsed_position_,
                                     buffer_.size() - parsed_position_);
      if (current.starts_with(kToolCallStart)) {
        parsed_position_ += kToolCallStart.size();
        inside_tool_call_ = true;
        continue;
      }
      if (current.starts_with(kFunctionStart)) {
        const std::size_t end = current.find('>');
        if (end == std::string_view::npos)
          break;
        current_function_ = std::string(
            current.substr(kFunctionStart.size(), end - kFunctionStart.size()));
        ++current_tool_index_;
        parameter_count_ = 0;
        json_started_ = false;
        result.tool_calls.push_back(
            {static_cast<std::size_t>(current_tool_index_), current_function_,
             ""});
        parsed_position_ += end + 1;
        continue;
      }
      if (current.starts_with(kParameterStart)) {
        const std::size_t name_end = current.find('>');
        if (name_end == std::string_view::npos)
          break;
        const std::string_view remainder = current.substr(name_end + 1);
        const std::size_t end_parameter = remainder.find(kParameterEnd);
        const std::size_t next_parameter = remainder.find(kParameterStart);
        const std::size_t end_function = remainder.find(kFunctionEnd);
        std::size_t end = std::string_view::npos;
        std::size_t end_token_length = 0;
        const auto consider = [&](std::size_t candidate,
                                  std::size_t token_length) {
          if (candidate != std::string_view::npos &&
              (end == std::string_view::npos || candidate < end)) {
            end = candidate;
            end_token_length = token_length;
          }
        };
        consider(end_parameter, kParameterEnd.size());
        consider(next_parameter, 0);
        consider(end_function, 0);
        if (end == std::string_view::npos)
          break;

        const std::string parameter_name(current.substr(
            kParameterStart.size(), name_end - kParameterStart.size()));
        const std::string_view raw_value = remainder.substr(0, end);
        if (!json_started_) {
          result.tool_calls.push_back(
              {static_cast<std::size_t>(current_tool_index_), std::nullopt,
               "{"});
          json_started_ = true;
        }
        std::string_view type = "string";
        if (const auto *tool = current_tool()) {
          const auto found = tool->parameter_types.find(parameter_name);
          if (found != tool->parameter_types.end())
            type = found->second;
        }
        std::string fragment;
        if (parameter_count_++ > 0)
          fragment += ", ";
        fragment += detail::quote_json(parameter_name) + ": " +
                    detail::encode_tool_parameter(raw_value, type);
        result.tool_calls.push_back(
            {static_cast<std::size_t>(current_tool_index_), std::nullopt,
             std::move(fragment)});
        parsed_position_ += name_end + 1 + end + end_token_length;
        continue;
      }
      if (current.starts_with(kFunctionEnd)) {
        if (!json_started_) {
          result.tool_calls.push_back(
              {static_cast<std::size_t>(current_tool_index_), std::nullopt,
               "{"});
          json_started_ = true;
        }
        result.tool_calls.push_back(
            {static_cast<std::size_t>(current_tool_index_), std::nullopt, "}"});
        parsed_position_ += kFunctionEnd.size();
        current_function_.clear();
        continue;
      }
      if (current.starts_with(kToolCallEnd)) {
        parsed_position_ += kToolCallEnd.size();
        inside_tool_call_ = false;
        continue;
      }

      const std::size_t next_angle = current.find('<');
      if (next_angle == std::string_view::npos) {
        if (is_partial_marker(current))
          break;
        if (!inside_tool_call_)
          result.content.append(current);
        parsed_position_ += current.size();
      } else if (next_angle == 0) {
        if (is_partial_marker(current))
          break;
        if (!inside_tool_call_)
          result.content.push_back('<');
        ++parsed_position_;
      } else {
        if (!inside_tool_call_)
          result.content.append(current.substr(0, next_angle));
        parsed_position_ += next_angle;
      }
    }
    if (parsed_position_ > 0) {
      buffer_.erase(0, parsed_position_);
      parsed_position_ = 0;
    }
    return result;
  }

  [[nodiscard]] ParsedToolStreamDelta
  parse_streaming_increment(std::string_view new_text) override {
    return parse(new_text);
  }

  [[nodiscard]] bool has_tool_calls() const noexcept override {
    return current_tool_index_ >= 0;
  }

private:
  [[nodiscard]] const FunctionTool *current_tool() const {
    for (const auto &tool : tools_)
      if (tool.name == current_function_)
        return &tool;
    return nullptr;
  }

  [[nodiscard]] static bool is_partial_marker(std::string_view value) {
    constexpr std::string_view markers[] = {kToolCallStart,  kToolCallEnd,
                                            kFunctionStart,  kFunctionEnd,
                                            kParameterStart, kParameterEnd};
    for (const auto marker : markers)
      if (marker.starts_with(value))
        return true;
    return false;
  }

  static constexpr std::string_view kToolCallStart = "<tool_call>";
  static constexpr std::string_view kToolCallEnd = "</tool_call>";
  static constexpr std::string_view kFunctionStart = "<function=";
  static constexpr std::string_view kFunctionEnd = "</function>";
  static constexpr std::string_view kParameterStart = "<parameter=";
  static constexpr std::string_view kParameterEnd = "</parameter>";

  std::vector<FunctionTool> tools_;
  std::string buffer_;
  std::size_t parsed_position_ = 0;
  std::int64_t current_tool_index_ = -1;
  std::size_t parameter_count_ = 0;
  bool json_started_ = false;
  bool inside_tool_call_ = false;
  std::string current_function_;
};

class Qwen3CoderDetector final : public BaseFormatDetector {
public:
  [[nodiscard]] ParsedAssistantOutput
  detect_and_parse(std::string_view text,
                   const std::vector<FunctionTool> &tools) const override {
    return parse_qwen_tool_calls(text, tools);
  }

  [[nodiscard]] std::unique_ptr<ToolCallStreamParser>
  make_stream_parser(std::vector<FunctionTool> tools) const override {
    return std::make_unique<QwenToolCallStreamParser>(std::move(tools));
  }

  // The qwen_xml structural tag of each eligible tool.
  [[nodiscard]] std::string
  structure_constraint(const ToolCallConstraint &constraint) const override {
    using namespace http_json;
    std::string tags = "[";
    bool first = true;
    for (const auto &tool : constraint.tools) {
      if (constraint.tool_choice == ToolChoice::Named &&
          tool.name != constraint.named_tool)
        continue;
      const qvac_grid::json::Value tool_value =
          qvac_grid::json::parse(tool.serialized_json);
      const auto &function = tool_value.at("function").object();
      const auto *parameters = optional(function, "parameters");
      if (!first)
        tags.push_back(',');
      first = false;
      tags += "{\"type\":\"tag\",\"begin\":\"" +
              json_escape("<tool_call>\n<function=" + tool.name + ">\n") +
              "\",\"content\":{\"type\":\"json_schema\",\"json_schema\":" +
              (parameters == nullptr ? R"({"type":"object"})"
                                     : serialize_json(*parameters)) +
              ",\"style\":\"qwen_xml\"},\"end\":\"" +
              json_escape("\n</function>\n</tool_call>") + "\"}";
    }
    tags.push_back(']');
    if (first)
      throw std::invalid_argument("tool constraint has no eligible functions");
    if (constraint.tool_choice == ToolChoice::Named)
      return "{\"type\":\"structural_tag\",\"format\":" +
             tags.substr(1, tags.size() - 2) + "}";
    if (constraint.tool_choice == ToolChoice::Required)
      return "{\"type\":\"structural_tag\",\"format\":{"
             "\"type\":\"tags_with_separator\",\"tags\":" +
             tags +
             ",\"separator\":\"\",\"at_least_one\":true,"
             "\"stop_after_first\":" +
             std::string(constraint.parallel_tool_calls ? "false" : "true") +
             "}}";
    return "{\"type\":\"structural_tag\",\"format\":{"
           "\"type\":\"triggered_tags\","
           "\"triggers\":[\"<tool_call>\\n<function=\"],\"tags\":" +
           tags +
           ",\"at_least_one\":false,\"stop_after_first\":" +
           std::string(constraint.parallel_tool_calls ? "false" : "true") +
           ",\"excludes\":" + structural_tag_excludes(constraint, {"<think>", "</think>"}) + "}}";
  }
};

} // namespace qvac_grid
