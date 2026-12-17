#pragma once

// serving_chat's parsing of a chat choice: the reasoning parser first (when
// one is configured and the request separates reasoning), then the tool-call
// parser on the normal text (when one is configured and the request has
// tools). Parsers are chosen by their --reasoning-parser / --tool-call-parser
// names, for any model (reasoning_parser.h,
// function_call/function_call_parser.h).

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "qvac_grid/function_call/base_format_detector.h"
#include "qvac_grid/entrypoints/http_serving.h"

namespace qvac_grid {

// The configured parser names; an empty name selects no parser.
struct ChatParsers {
  std::string reasoning_parser;
  std::string tool_call_parser;
};

// Reasoning-parser options for one request: force_reasoning (forced by the
// template or enabled by the request), request.separate_reasoning,
// request.stream_reasoning, the continue_final_message previous_content, and
// chat_template_kwargs.force_nonempty_content.
struct ReasoningParseOptions {
  bool force_reasoning = false;
  bool separate_reasoning = true;
  bool stream_reasoning = true;
  bool force_nonempty_content = false;
  std::string previous_content;
};

// A streamed choice's parser.
class ServingOutputStreamParser {
public:
  virtual ~ServingOutputStreamParser() = default;
  [[nodiscard]] virtual ParsedToolStreamDelta
  parse(std::string_view new_text) = 0;
  [[nodiscard]] virtual ParsedToolStreamDelta finish() = 0;
  [[nodiscard]] virtual bool has_tool_calls() const noexcept = 0;
};

// Throws std::invalid_argument, naming the registered parsers, for a name no
// parser is registered under.
void validate_chat_parsers(const ChatParsers &parsers);

[[nodiscard]] ParsedAssistantOutput
parse_chat_output(std::string_view text, const std::vector<FunctionTool> &tools,
                  const ReasoningParseOptions &options, const ChatParsers &parsers);
[[nodiscard]] ParsedAssistantOutput
parse_chat_output(std::string_view text, const std::vector<FunctionTool> &tools,
                  bool force_reasoning, bool separate_reasoning, const ChatParsers &parsers);

[[nodiscard]] std::unique_ptr<ServingOutputStreamParser>
make_chat_stream_parser(std::vector<FunctionTool> tools, const ReasoningParseOptions &options,
                        const ChatParsers &parsers);
[[nodiscard]] std::unique_ptr<ServingOutputStreamParser>
make_chat_stream_parser(std::vector<FunctionTool> tools, bool force_reasoning,
                        bool separate_reasoning, const ChatParsers &parsers);

// The configured tool-call parser's format; nullptr when none is configured.
[[nodiscard]] const BaseFormatDetector *chat_tool_call_detector(const ChatParsers &parsers);

// The structural-tag constraint of the configured tool-call parser. Throws
// std::logic_error when none is configured.
[[nodiscard]] std::string tool_call_structural_tag(const ChatParsers &parsers,
                                                   const ToolCallConstraint &constraint);

}  // namespace qvac_grid
