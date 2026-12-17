#pragma once

// A tool-call format: one-shot parsing of a finished output, a per-request
// streaming parser, and the structural tag that constrains tool calls
// (structure_constraint). Formats are registered by their --tool-call-parser
// name (function_call_parser.h).

#include <algorithm>
#include <initializer_list>
#include <memory>
#include "qvac_grid/utils/json.h"
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/entrypoints/http_serving.h"

namespace qvac_grid {

// The tools a request's tool-call constraint covers (FunctionCallParser's
// tools and get_structure_constraint's tool_choice).
struct ToolCallConstraint {
  std::span<const FunctionTool> tools;
  ToolChoice tool_choice = ToolChoice::Auto;
  std::string_view named_tool;
  bool parallel_tool_calls = true;
  // SGLANG_TOOL_STRICT_LEVEL >= PARAMETER: every tool is copied with
  // strict=True before building the constraint.
  bool force_strict = false;
  // A configured reasoning detector owns these tokens, including when
  // reasoning stays inline.
  std::vector<std::string> reasoning_tokens;
};

inline std::string structural_tag_excludes(
    const ToolCallConstraint& constraint, std::initializer_list<std::string_view> tokens) {
  std::string result = "[";
  for (const auto token : tokens) {
    if (std::find(constraint.reasoning_tokens.begin(), constraint.reasoning_tokens.end(), token) !=
        constraint.reasoning_tokens.end()) continue;
    if (result.size() > 1) result += ',';
    result += qvac_grid::json::quote_string(token);
  }
  return result + ']';
}

// One request's streaming state.
class ToolCallStreamParser {
 public:
  virtual ~ToolCallStreamParser() = default;
  // parse_streaming_increment: the normal text and tool-call deltas.
  [[nodiscard]] virtual ParsedToolStreamDelta
  parse_streaming_increment(std::string_view new_text) = 0;
  // What the format still releases when the stream ends; nothing unless the
  // detector overrides it.
  [[nodiscard]] virtual ParsedToolStreamDelta finish() { return {}; }
  [[nodiscard]] virtual bool has_tool_calls() const noexcept = 0;
};

class BaseFormatDetector {
 public:
  virtual ~BaseFormatDetector() = default;
  // detect_and_parse on a complete output.
  [[nodiscard]] virtual ParsedAssistantOutput
  detect_and_parse(std::string_view text, const std::vector<FunctionTool> &tools) const = 0;
  [[nodiscard]] virtual std::unique_ptr<ToolCallStreamParser>
  make_stream_parser(std::vector<FunctionTool> tools) const = 0;
  // Whether structure_constraint can constrain this format. Without it,
  // required and named tool choices use the JSON-array schema
  // (json_schema_constraint.h) and strict automatic choices are not
  // constrained.
  [[nodiscard]] virtual bool supports_structural_tag() const noexcept { return true; }
  // Whether a request with these tools and this tool choice is constrained
  // by full_assistant_grammar instead of structure_constraint: a grammar
  // over the whole assistant turn (reasoning, text and tool calls) applied
  // from the first output token, outside the reasoning constraint wrapper.
  // A required or named choice is then parsed in the format's own syntax.
  [[nodiscard]] virtual bool uses_full_assistant_grammar(const ToolCallConstraint &) const {
    return false;
  }
  // The EBNF grammar; `thinking` tells whether the turn opens in reasoning.
  // Throws for tool schemas it cannot express; the request then goes
  // unconstrained.
  [[nodiscard]] virtual std::string full_assistant_grammar(const ToolCallConstraint &,
                                                           bool /*thinking*/) const {
    throw std::logic_error("this tool-call format has no full-assistant grammar");
  }
  // get_structure_constraint: the structural tag for a required, named or
  // strict tool call in this format.
  [[nodiscard]] virtual std::string
  structure_constraint(const ToolCallConstraint &constraint) const = 0;
};

}  // namespace qvac_grid
