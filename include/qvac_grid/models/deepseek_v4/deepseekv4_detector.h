#pragma once

// DeepSeekV4Detector parses DeepSeek V4 and V4.1 (kDeepseekV41Tags) tool calls
// with the V3.2 DSML parser. Format data selects tag spellings and
// structural-tag XML style; malformed invokes fail closed and complete invokes
// stream once.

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

// The V4 and V4.1 detectors share the V3.2 parser and differ only in DSML tag
// spelling. Keep the spelling as format data for all parse modes.
struct DeepseekDsmlTags {
  std::string_view calls_open, calls_end, invoke_open, invoke_end;
  std::string_view parameter_open, parameter_end, xml_style;
};
inline constexpr DeepseekDsmlTags kDeepseekV4Tags{
    "<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>",
    "<｜DSML｜invoke", "</｜DSML｜invoke>",
    "<｜DSML｜parameter", "</｜DSML｜parameter>", "deepseek_xml"};
inline constexpr DeepseekDsmlTags kDeepseekV41Tags{
    "<｜DSML｜ calls>", "</｜DSML｜ calls>",
    "<｜DSML｜ invoke", "</｜DSML｜ invoke>",
    "<｜DSML｜ parameter", "</｜DSML｜ parameter>", "deepseek_v4_1_xml"};

namespace detail {

// The parameters of one invoke block (XML parameter tags or an inline JSON
// object) as a JSON object string, serialized with ensure_ascii=False.
inline std::string parse_deepseek_dsml_parameters(
    std::string_view invoke_content, const DeepseekDsmlTags& tags = kDeepseekV4Tags) {
  const std::string_view parameter_open = tags.parameter_open;
  const std::string_view parameter_end = tags.parameter_end;
  const std::string_view stripped = python_strip(invoke_content);
  if (stripped.starts_with("{")) {
    (void)PythonJsonRoundTrip::normalize(stripped, false);
    return std::string(stripped);
  }
  std::vector<std::pair<std::string, std::string>> parameters;
  const auto assign = [&](std::string key, std::string value) {
    auto existing = std::find_if(parameters.begin(), parameters.end(),
                                 [&](const auto& p) { return p.first == key; });
    if (existing != parameters.end())
      existing->second = std::move(value);
    else
      parameters.emplace_back(std::move(key), std::move(value));
  };
  const auto skip_space = [&](std::size_t at, bool at_least_one) -> std::size_t {
    std::size_t count = 0;
    while (at < invoke_content.size()) {
      const std::size_t length = python_space_length(invoke_content, at);
      if (length == 0) break;
      at += length;
      ++count;
    }
    if (at_least_one && count == 0) return std::string_view::npos;
    return at;
  };
  // re.finditer(parameter_regex, invoke_content, re.DOTALL)
  std::size_t search = 0, last_match_end = 0;
  std::string leftover;
  bool matched_parameter = false;
  while (true) {
    const std::size_t start = invoke_content.find(parameter_open, search);
    if (start == std::string_view::npos) break;
    std::size_t p = skip_space(start + parameter_open.size(), true);
    std::size_t name_end = std::string_view::npos;
    std::size_t flag_end = std::string_view::npos;
    std::size_t value_begin = std::string_view::npos;
    std::size_t value_end = std::string_view::npos;
    if (p != std::string_view::npos && invoke_content.substr(p).starts_with("name=\"")) {
      const std::size_t name_begin = p + 6;
      name_end = invoke_content.find('"', name_begin);
      if (name_end != std::string_view::npos && name_end > name_begin) {
        p = skip_space(name_end + 1, true);
        if (p != std::string_view::npos && invoke_content.substr(p).starts_with("string=\"")) {
          const std::size_t flag_begin = p + 8;
          flag_end = invoke_content.find('"', flag_begin);
          if (flag_end != std::string_view::npos && flag_end > flag_begin) {
            p = skip_space(flag_end + 1, false);
            if (p < invoke_content.size() && invoke_content[p] == '>') {
              value_begin = p + 1;
              value_end = invoke_content.find(parameter_end, value_begin);
            }
          }
        }
      }
    }
    if (value_end == std::string_view::npos) {
      search = start + 1;
      continue;
    }
    matched_parameter = true;
    leftover += invoke_content.substr(last_match_end, start - last_match_end);
    const std::size_t name_begin = invoke_content.rfind("name=\"", name_end) + 6;
    const std::size_t flag_begin = invoke_content.rfind("string=\"", flag_end) + 8;
    const std::string key(invoke_content.substr(name_begin, name_end - name_begin));
    const std::string_view flag = invoke_content.substr(flag_begin, flag_end - flag_begin);
    const std::string_view value = python_strip(
        invoke_content.substr(value_begin, value_end - value_begin));
    if (flag == "true") {
      assign(key, quote_json(value));
    } else {
      std::string normalized;
      try {
        normalized = PythonJsonRoundTrip::normalize(value, false);
      } catch (const std::exception&) {
        normalized = quote_json(value);
      }
      assign(key, std::move(normalized));
    }
    search = value_end + parameter_end.size();
    last_match_end = search;
  }
  leftover += invoke_content.substr(last_match_end);
  if (leftover.find("｜DSML｜") != std::string::npos ||
      (!matched_parameter && !python_strip(leftover).empty()))
    throw std::invalid_argument("Malformed DeepSeek tool parameter");
  std::string out = "{";
  for (std::size_t i = 0; i < parameters.size(); ++i) {
    if (i) out += ", ";
    out += quote_json(parameters[i].first);
    out += ": ";
    out += parameters[i].second;
  }
  out += '}';
  return out;
}

struct InvokeMatch {
  std::size_t start = 0;
  std::size_t end = 0;
  std::string name;
  std::string_view body;
  bool complete = false;
};

// re.search(invoke_regex, text, re.DOTALL)
inline std::optional<InvokeMatch> search_invoke(std::string_view text, const DeepseekDsmlTags& tags) {
  const std::string_view invoke_open = tags.invoke_open;
  const std::string_view invoke_end = tags.invoke_end;
  const auto skip = [&](std::size_t at, bool at_least_one) -> std::size_t {
    std::size_t count = 0;
    while (at < text.size()) {
      const std::size_t length = python_space_length(text, at);
      if (length == 0) break;
      at += length;
      ++count;
    }
    return at_least_one && count == 0 ? std::string_view::npos : at;
  };
  std::size_t search = 0;
  while (true) {
    const std::size_t start = text.find(invoke_open, search);
    if (start == std::string_view::npos) return std::nullopt;
    search = start + 1;
    std::size_t p = skip(start + invoke_open.size(), true);
    if (p == std::string_view::npos || !text.substr(p).starts_with("name=\""))
      continue;
    const std::size_t name_begin = p + 6;
    const std::size_t name_end = text.find('"', name_begin);
    if (name_end == std::string_view::npos || name_end == name_begin) continue;
    InvokeMatch match;
    match.start = start;
    match.name.assign(python_strip(text.substr(name_begin, name_end - name_begin)));
    p = skip(name_end + 1, false);
    if (text.substr(p).starts_with("/>")) {
      match.end = p + 2;
      match.complete = true;
      return match;
    }
    if (p >= text.size() || text[p] != '>') continue;
    const std::size_t body_begin = p + 1;
    const std::size_t body_end = text.find(invoke_end, body_begin);
    if (body_end == std::string_view::npos) {
      std::string_view body = text.substr(body_begin);
      // Python `$` also matches before one trailing newline.
      if (body.ends_with('\n')) body.remove_suffix(1);
      match.body = body;
      match.end = body_begin + body.size();
      match.complete = false;
    } else {
      match.body = text.substr(body_begin, body_end - body_begin);
      match.end = body_end + invoke_end.size();
      match.complete = true;
    }
    return match;
  }
}

inline std::string dsml_text_before(std::string_view text) {
  std::size_t at = text.find("｜DSML｜");
  if (at == std::string_view::npos) return std::string(text);
  if (at >= 2 && text.substr(at - 2, 2) == "</") at -= 2;
  else if (at >= 1 && text[at - 1] == '<') --at;
  auto before = text.substr(0, at);
  if (before.ends_with("\n\n")) before.remove_suffix(2);
  return std::string(before);
}

// Accept complete wrapped/bare invokes, drop malformed invokes individually,
// and preserve only prose preceding DSML.
inline ParsedAssistantOutput parse_deepseek_v4_tool_calls(
    std::string_view text, const std::vector<FunctionTool>& tools,
    bool filter_unknown_tools, const DeepseekDsmlTags& tags = kDeepseekV4Tags) {
  const auto at = text.find(tags.calls_open);
  ParsedAssistantOutput result;
  std::vector<std::string_view> sections;
  if (at == std::string_view::npos) {
    const auto invoke = text.find(tags.invoke_open);
    if (invoke == std::string_view::npos) return {std::string(text), {}, {}};
    result.content = dsml_text_before(text);
    sections.push_back(text.substr(invoke));
  } else {
    auto before = text.substr(0, at);
    if (before.ends_with("\n\n")) before.remove_suffix(2);
    result.content = before;
    for (std::size_t cursor = 0;;) {
      const auto begin = text.find(tags.calls_open, cursor);
      if (begin == std::string_view::npos) break;
      const auto body = begin + tags.calls_open.size();
      const auto end = text.find(tags.calls_end, body);
      if (end == std::string_view::npos) break;
      sections.push_back(text.substr(body, end - body));
      cursor = end + tags.calls_end.size();
    }
  }
  for (auto section : sections) {
    while (const auto match = search_invoke(section, tags)) {
      section.remove_prefix(match->end);
      if (!match->complete) continue;
      try {
        auto arguments = parse_deepseek_dsml_parameters(match->body, tags);
        arguments = PythonJsonRoundTrip::normalize(arguments, false);
        if (filter_unknown_tools &&
            std::none_of(tools.begin(), tools.end(), [&](const auto& tool) { return tool.name == match->name; })) {
          const char* forward = std::getenv("SGLANG_FORWARD_UNKNOWN_TOOLS");
          std::string flag = forward ? forward : "";
          std::transform(flag.begin(), flag.end(), flag.begin(), [](unsigned char c) { return std::tolower(c); });
          if (flag != "true" && flag != "1") continue;
        }
        result.tool_calls.push_back({match->name, std::move(arguments)});
      } catch (const std::exception&) {
        // A malformed invoke is dropped; subsequent invokes can still parse.
      }
    }
  }
  return result;
}

// DSML tool-call streaming: complete invokes are emitted once; malformed or
// incomplete DSML is never exposed as assistant content.
class DeepseekV4ToolCallStreamParser final : public ToolCallStreamParser {
 public:
  explicit DeepseekV4ToolCallStreamParser(
      std::vector<FunctionTool> tools, DeepseekDsmlTags tags = kDeepseekV4Tags)
      : tools_(std::move(tools)), tags_(tags) {}

  [[nodiscard]] ParsedToolStreamDelta
  parse_streaming_increment(std::string_view new_text) override {
    ParsedToolStreamDelta result;
    feed_tool_parser(std::string(new_text), result);
    return result;
  }

  [[nodiscard]] ParsedToolStreamDelta finish() override {
    ParsedToolStreamDelta result;
    if (current_tool_id_ == -1) result.content = dsml_text_before(buffer_);
    buffer_.clear();
    return result;
  }

  [[nodiscard]] bool has_tool_calls() const noexcept override {
    return parsed_tool_calls_;
  }

 private:
  void feed_tool_parser(std::string text, ParsedToolStreamDelta &result) {
    // Work on whole code points: never let a split multi-byte sequence reach
    // the marker checks.
    text = utf8_tail_ + text;
    utf8_tail_.clear();
    const std::size_t incomplete = incomplete_utf8_tail(text);
    if (incomplete != 0) {
      utf8_tail_ = text.substr(text.size() - incomplete);
      text.resize(text.size() - incomplete);
    }
    if (!text.empty()) increment(text, result);
  }

  static std::size_t incomplete_utf8_tail(std::string_view text) {
    std::size_t back = 0;
    while (back < text.size() && back < 4) {
      const unsigned char c = static_cast<unsigned char>(text[text.size() - 1 - back]);
      ++back;
      if ((c & 0xc0) != 0x80) {
        const std::size_t need = c < 0x80 ? 1 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
        return back < need ? back : 0;
      }
    }
    return 0;
  }

  static std::string remove_suffix(std::string text, std::string_view suffix) {
    if (text.ends_with(suffix)) text.resize(text.size() - suffix.size());
    return text;
  }

  static std::string erase_all(std::string text, std::string_view token) {
    for (std::size_t at = text.find(token); at != std::string::npos;
         at = text.find(token, at))
      text.erase(at, token.size());
    return text;
  }

  void increment(const std::string& new_text, ParsedToolStreamDelta& result) {
    buffer_ += new_text;
    std::string current = buffer_;
    const bool potentially_dsml = current.find("｜DSML｜") != std::string::npos ||
        current.find("<｜") != std::string::npos || current.find("</｜") != std::string::npos;
    const auto stripped = python_rstrip(current);
    const bool ends_with_prefix = stripped.ends_with("<") || stripped.ends_with("<｜") ||
        stripped.ends_with("</") || stripped.ends_with("</｜");
    const bool has_call = current.find(tags_.calls_open) != std::string::npos ||
        current.find(tags_.invoke_open) != std::string::npos;
    if (!has_call && !potentially_dsml && !ends_with_prefix) {
      if (stripped.empty()) return;
      buffer_ = current.substr(stripped.size());
      result.content = erase_all(erase_all(std::string(stripped), tags_.calls_end), tags_.invoke_end);
      return;
    }
    while (const auto match = search_invoke(current, tags_)) {
      if (!match->complete) break;
      if (current_tool_id_ == -1) {
        current_tool_id_ = 0;
        std::size_t start = match->start;
        const auto bot = current.rfind(tags_.calls_open, start);
        if (bot != std::string::npos) start = bot;
        result.content = remove_suffix(current.substr(0, start), "\n\n");
      }
      try {
        auto parameters = parse_deepseek_dsml_parameters(match->body, tags_);
        result.tool_calls.push_back({static_cast<std::size_t>(current_tool_id_), match->name,
                                     std::move(parameters)});
        parsed_tool_calls_ = true;
        ++current_tool_id_;
      } catch (const std::exception&) {
        // Fail closed for this invoke, then continue to the next one.
      }
      buffer_ = current.substr(match->end);
      current = buffer_;
    }
  }

  std::vector<FunctionTool> tools_;
  DeepseekDsmlTags tags_;
  bool parsed_tool_calls_ = false;
  long current_tool_id_ = -1;
  std::string utf8_tail_;
  std::string buffer_;
};

} // namespace detail

class DeepSeekV4Detector final : public BaseFormatDetector {
public:
  explicit DeepSeekV4Detector(DeepseekDsmlTags tags = kDeepseekV4Tags) : tags_(tags) {}
  [[nodiscard]] ParsedAssistantOutput
  detect_and_parse(std::string_view text,
                   const std::vector<FunctionTool> &tools) const override {
    return detail::parse_deepseek_v4_tool_calls(text, tools, true, tags_);
  }

  [[nodiscard]] std::unique_ptr<ToolCallStreamParser>
  make_stream_parser(std::vector<FunctionTool> tools) const override {
    return std::make_unique<detail::DeepseekV4ToolCallStreamParser>(std::move(tools), tags_);
  }

  // The structural-tag constraint for the deepseekv4 detector. `force_strict`
  // is SGLANG_TOOL_STRICT_LEVEL >= PARAMETER, which treats every tool as
  // strict=True when building the tag. The tag is always built with
  // thinking_mode=False: the DeepSeek V4 server always runs with
  // --reasoning-parser deepseek-v4, so the reasoning wrapper
  // (wrap_reasoning_constraint, require_reasoning) owns the <think>...</think>
  // prefix instead of the structural tag.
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
      // XGrammar uses property declaration order. Preserve the same schema
      // order used by the tool prompt rather than sorting its keys.
      const auto raw_parameters =
          raw_json_member(tool.function_schema_json, "parameters");
      const bool strict = constraint.force_strict || tool.strict.value_or(true);
      const std::string schema =
          !strict || parameters == nullptr || parameters->is_null()
              ? "true"
              : raw_parameters ? std::string(*raw_parameters)
                               : serialize_json(*parameters);
      if (!first) tags.push_back(',');
      first = false;
      tags += "{\"type\":\"tag\",\"begin\":\"" +
              json_escape(std::string(tags_.invoke_open) + " name=\"" + tool.name + "\">\n") +
              "\",\"content\":{\"type\":\"json_schema\",\"json_schema\":" +
              schema + ",\"style\":\"" + std::string(tags_.xml_style) + "\",\"any_order\":false,\"max_whitespace_cnt\":null},\"end\":\"" +
              json_escape(std::string(tags_.invoke_end) + "\n") + "\"}";
    }
    tags.push_back(']');
    if (first)
      throw std::invalid_argument("tool constraint has no eligible functions");

    const std::string open =
        "{\"type\":\"const_string\",\"value\":\"" +
        json_escape("\n\n" + std::string(tags_.calls_open) + "\n") + "\"}";
    const std::string close =
        "{\"type\":\"const_string\",\"value\":\"" +
        json_escape(tags_.calls_end) + "\"}";
    const std::string calls =
        "{\"type\":\"tags_with_separator\",\"tags\":" + tags +
        ",\"separator\":\"\",\"at_least_one\":true,"
        "\"stop_after_first\":" + std::string(constraint.parallel_tool_calls ? "false" : "true") + "}";
    std::string suffix;
    if (constraint.tool_choice == ToolChoice::Auto) {
      suffix = "{\"type\":\"triggered_tags\",\"triggers\":[\"" +
               json_escape(tags_.calls_open) +
               "\"],\"tags\":[{\"type\":\"tag\",\"begin\":\"" +
               json_escape(std::string(tags_.calls_open) + "\n") +
               "\",\"content\":" + calls + ",\"end\":\"" +
               json_escape(tags_.calls_end) +
               "\"}],\"at_least_one\":false,\"stop_after_first\":" +
               std::string(constraint.parallel_tool_calls ? "false" : "true") + ","
               "\"excludes\":" + structural_tag_excludes(constraint, {"<think>", "</think>"}) + "}";
    } else {
      const std::string call_format =
          constraint.tool_choice == ToolChoice::Named
              ? tags.substr(1, tags.size() - 2)
              : calls;
      suffix = "{\"type\":\"sequence\",\"elements\":[" + open +
               "," + call_format + "," + close + "]}";
    }
    return "{\"type\":\"structural_tag\",\"format\":" + suffix + "}";
  }
private:
  DeepseekDsmlTags tags_;
};

} // namespace qvac_grid
