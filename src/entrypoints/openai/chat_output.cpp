#include "qvac_grid/entrypoints/openai/serving_chat.h"

#include "qvac_grid/function_call/function_call_parser.h"
#include "qvac_grid/parser/reasoning_parser.h"

#include <optional>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

std::string joined(const std::vector<std::string> &names) {
  std::string text;
  for (const auto &name : names) text += (text.empty() ? "" : ", ") + name;
  return text;
}

const BaseFormatDetector *tool_detector(const ChatParsers &parsers) {
  if (parsers.tool_call_parser.empty()) return nullptr;
  const BaseFormatDetector *detector = find_tool_call_detector(parsers.tool_call_parser);
  if (detector == nullptr)
    throw std::invalid_argument("unsupported tool-call parser " + parsers.tool_call_parser);
  return detector;
}

// ReasoningParser(model_type, stream_reasoning, force_reasoning, request), or
// none when no parser is configured or the request keeps reasoning inline.
std::optional<ReasoningFormatDetector> reasoning_detector(const ChatParsers &parsers,
                                                          const ReasoningParseOptions &options,
                                                          bool stream_reasoning) {
  if (parsers.reasoning_parser.empty() || !options.separate_reasoning) return std::nullopt;
  auto detector =
      make_reasoning_detector(parsers.reasoning_parser, options.force_reasoning,
                              stream_reasoning, options.previous_content,
                              options.force_nonempty_content);
  if (!detector)
    throw std::invalid_argument("unsupported reasoning parser " + parsers.reasoning_parser);
  return detector;
}

void append(ParsedToolStreamDelta &into, ParsedToolStreamDelta delta) {
  into.content += delta.content;
  into.tool_calls.insert(into.tool_calls.end(), std::make_move_iterator(delta.tool_calls.begin()),
                         std::make_move_iterator(delta.tool_calls.end()));
}

// Every streamed delta goes through the reasoning parser first; only its
// normal text reaches the tool-call parser. At the end of the stream the
// reasoning parser's remainder is parsed for tool calls before the tool-call
// parser's own flush (its finish()).
class ChatStreamParser final : public ServingOutputStreamParser {
public:
  ChatStreamParser(std::optional<ReasoningFormatDetector> reasoning,
                   std::unique_ptr<ToolCallStreamParser> tools)
      : reasoning_(std::move(reasoning)), tools_(std::move(tools)) {}

  [[nodiscard]] ParsedToolStreamDelta parse(std::string_view new_text) override {
    ParsedToolStreamDelta result;
    std::string text;
    if (reasoning_) {
      auto reasoning = reasoning_->parse_streaming_increment(new_text);
      result.reasoning_content = std::move(reasoning.reasoning_text);
      text = std::move(reasoning.normal_text);
    } else {
      text.assign(new_text);
    }
    if (!tools_) {
      result.content = std::move(text);
      return result;
    }
    append(result, tools_->parse_streaming_increment(text));
    return result;
  }

  [[nodiscard]] ParsedToolStreamDelta finish() override {
    ParsedToolStreamDelta result;
    if (reasoning_) {
      auto reasoning = reasoning_->finish();
      result.reasoning_content = std::move(reasoning.reasoning_text);
      if (!tools_) {
        result.content = std::move(reasoning.normal_text);
        return result;
      }
      append(result, tools_->parse_streaming_increment(reasoning.normal_text));
    }
    if (tools_) append(result, tools_->finish());
    return result;
  }

  [[nodiscard]] bool has_tool_calls() const noexcept override {
    return tools_ && tools_->has_tool_calls();
  }

private:
  std::optional<ReasoningFormatDetector> reasoning_;
  std::unique_ptr<ToolCallStreamParser> tools_;
};

ReasoningParseOptions options_of(bool force_reasoning, bool separate_reasoning) {
  ReasoningParseOptions options;
  options.force_reasoning = force_reasoning;
  options.separate_reasoning = separate_reasoning;
  return options;
}

}  // namespace

void validate_chat_parsers(const ChatParsers &parsers) {
  if (!parsers.reasoning_parser.empty() &&
      !make_reasoning_detector(parsers.reasoning_parser, false))
    throw std::invalid_argument("--reasoning-parser " + parsers.reasoning_parser +
                                " is not supported (native parsers: " +
                                joined(reasoning_parser_names()) + ")");
  if (!parsers.tool_call_parser.empty() && !find_tool_call_detector(parsers.tool_call_parser))
    throw std::invalid_argument("--tool-call-parser " + parsers.tool_call_parser +
                                " is not supported (native parsers: " +
                                joined(tool_call_parser_names()) + ")");
}

ParsedAssistantOutput parse_chat_output(std::string_view text,
                                        const std::vector<FunctionTool> &tools,
                                        const ReasoningParseOptions &options,
                                        const ChatParsers &parsers) {
  std::string normal_text(text);
  std::string reasoning_text;
  if (auto reasoning = reasoning_detector(parsers, options, /*stream_reasoning=*/false)) {
    auto parsed = reasoning->detect_and_parse(text);
    normal_text = std::move(parsed.normal_text);
    reasoning_text = std::move(parsed.reasoning_text);
  }
  const BaseFormatDetector *detector = tool_detector(parsers);
  ParsedAssistantOutput output = tools.empty() || detector == nullptr
                                     ? ParsedAssistantOutput{std::move(normal_text), {}, {}}
                                     : detector->detect_and_parse(normal_text, tools);
  output.reasoning_content = std::move(reasoning_text);
  return output;
}

ParsedAssistantOutput parse_chat_output(std::string_view text,
                                        const std::vector<FunctionTool> &tools,
                                        bool force_reasoning, bool separate_reasoning,
                                        const ChatParsers &parsers) {
  return parse_chat_output(text, tools, options_of(force_reasoning, separate_reasoning),
                           parsers);
}

std::unique_ptr<ServingOutputStreamParser>
make_chat_stream_parser(std::vector<FunctionTool> tools, const ReasoningParseOptions &options,
                        const ChatParsers &parsers) {
  const BaseFormatDetector *detector = tool_detector(parsers);
  std::unique_ptr<ToolCallStreamParser> tool_parser;
  if (detector != nullptr && !tools.empty()) tool_parser = detector->make_stream_parser(std::move(tools));
  return std::make_unique<ChatStreamParser>(
      reasoning_detector(parsers, options, options.stream_reasoning), std::move(tool_parser));
}

std::unique_ptr<ServingOutputStreamParser>
make_chat_stream_parser(std::vector<FunctionTool> tools, bool force_reasoning,
                        bool separate_reasoning, const ChatParsers &parsers) {
  return make_chat_stream_parser(std::move(tools),
                                 options_of(force_reasoning, separate_reasoning), parsers);
}

const BaseFormatDetector *chat_tool_call_detector(const ChatParsers &parsers) {
  return tool_detector(parsers);
}

std::string tool_call_structural_tag(const ChatParsers &parsers,
                                     const ToolCallConstraint &constraint) {
  const BaseFormatDetector *detector = tool_detector(parsers);
  if (detector == nullptr)
    throw std::logic_error("a tool-call constraint needs a tool-call parser");
  ToolCallConstraint resolved = constraint;
  if (!parsers.reasoning_parser.empty()) {
    const auto reasoning = make_reasoning_detector(parsers.reasoning_parser, false, true);
    if (!reasoning)
      throw std::invalid_argument("unsupported reasoning parser " + parsers.reasoning_parser);
    resolved.reasoning_tokens = {reasoning->think_start_token(), reasoning->think_end_token()};
  }
  return detector->structure_constraint(resolved);
}

}  // namespace qvac_grid
