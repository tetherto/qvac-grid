#pragma once

// The GLM XML key/value tool-call formats:
//   glm45 (also registered as glm):
//     <tool_call>NAME\n<arg_key>K</arg_key>\n<arg_value>V</arg_value>\n</tool_call>
//   glm47:
//     <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
// Argument values are typed from the tool's JSON schema; streaming converts
// the key/value tags to JSON argument deltas as they arrive. glm45 has no
// structural tag: required and named tool choices use the JSON-array
// constraint. glm47's structural tag constrains each call's arguments with
// the glm_xml schema style.

#include "qvac_grid/function_call/base_format_detector.h"

namespace qvac_grid {

class Glm4MoeDetector final : public BaseFormatDetector {
 public:
  [[nodiscard]] ParsedAssistantOutput
  detect_and_parse(std::string_view text, const std::vector<FunctionTool> &tools) const override;
  [[nodiscard]] std::unique_ptr<ToolCallStreamParser>
  make_stream_parser(std::vector<FunctionTool> tools) const override;
  [[nodiscard]] bool supports_structural_tag() const noexcept override { return false; }
  [[nodiscard]] std::string structure_constraint(const ToolCallConstraint &constraint) const override;
};

class Glm47MoeDetector final : public BaseFormatDetector {
 public:
  [[nodiscard]] ParsedAssistantOutput
  detect_and_parse(std::string_view text, const std::vector<FunctionTool> &tools) const override;
  [[nodiscard]] std::unique_ptr<ToolCallStreamParser>
  make_stream_parser(std::vector<FunctionTool> tools) const override;
  // The tag is built without a reasoning prefix: the reasoning parser's
  // constraint wrapper owns the <think>...</think> block.
  [[nodiscard]] std::string structure_constraint(const ToolCallConstraint &constraint) const override;
  // Requests with tools, none of them strict, are constrained by a grammar
  // over the whole turn: reasoning up to </think> (when the turn opens in
  // reasoning), text without the format's control tokens, then tool calls
  // whose argument keys and shallow value types follow each tool's schema.
  // Arguments may be omitted, repeated or reordered.
  [[nodiscard]] bool uses_full_assistant_grammar(const ToolCallConstraint &constraint) const override;
  [[nodiscard]] std::string full_assistant_grammar(const ToolCallConstraint &constraint,
                                                   bool thinking) const override;
};

}  // namespace qvac_grid
