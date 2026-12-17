#pragma once

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

struct ReasoningParseResult {
  std::string normal_text;
  std::string reasoning_text;
};

// Splits model output into reasoning and normal text, whole or streamed.
// Model adapters below only supply each detector's tokens and defaults. A tool
// start need not begin a line (no detector a served model uses requires it).
class ReasoningFormatDetector {
public:
  // `previous_content` is the continue_final_message support: the final
  // assistant message already in the prompt decides the initial reasoning
  // state and whether a </think> was already consumed.
  ReasoningFormatDetector(std::string think_start_token,
                          std::string think_end_token,
                          std::string tool_start_token = {},
                          bool force_reasoning = false,
                          bool stream_reasoning = true,
                          bool force_nonempty_content = false,
                          std::string previous_content = {})
      : think_start_token_(std::move(think_start_token)),
        think_end_token_(std::move(think_end_token)),
        tool_start_token_(std::move(tool_start_token)),
        previous_content_(std::move(previous_content)),
        in_reasoning_(force_reasoning),
        stream_reasoning_(stream_reasoning),
        force_nonempty_content_(force_nonempty_content) {
    if (previous_content_.find(think_start_token_) != std::string::npos)
      in_reasoning_ = true;
    if (previous_content_.find(think_end_token_) != std::string::npos)
      in_reasoning_ = false;
  }

  // detector.think_end_token: the scheduler's grammar backend encodes it
  // for the reasoning grammar wrapper and reasoning_tokens.
  [[nodiscard]] const std::string &think_start_token() const noexcept {
    return think_start_token_;
  }

  [[nodiscard]] const std::string &think_end_token() const noexcept {
    return think_end_token_;
  }

  [[nodiscard]] ReasoningParseResult
  detect_and_parse(std::string_view text) const {
    ReasoningParseResult result = detect_and_parse_impl(text);
    if (force_nonempty_content_ && result.normal_text.empty())
      std::swap(result.normal_text, result.reasoning_text);
    return result;
  }

  [[nodiscard]] ReasoningParseResult
  parse_streaming_increment(std::string_view new_text) {
    buffer_.append(new_text);
    std::string current_text = buffer_;
    const std::string think_start_text =
        think_start_token_ + think_start_self_label_;

    std::vector<std::string_view> tokens_to_check = {
        think_start_text, think_end_token_};
    if (!tool_start_token_.empty())
      tokens_to_check.push_back(tool_start_token_);
    for (const std::string_view token : tokens_to_check) {
      if (token != current_text && token.starts_with(current_text))
        return {};
    }

    if (!stripped_think_start_) {
      const std::size_t start = current_text.find(think_start_text);
      if (start != std::string::npos) {
        current_text.erase(start, think_start_text.size());
        buffer_ = current_text;
        stripped_think_start_ = true;
        in_reasoning_ = true;
      }
    }

    if (in_reasoning_) {
      const std::size_t end = current_text.find(think_end_token_);
      if (end != std::string::npos) {
        ReasoningParseResult result{
            current_text.substr(end + think_end_token_.size()),
            current_text.substr(0, end)};
        buffer_.clear();
        in_reasoning_ = false;
        accumulate_for_nonempty(result);
        return result;
      }
    }

    if (in_reasoning_) {
      if (!tool_start_token_.empty()) {
        const std::size_t tool = current_text.find(tool_start_token_);
        if (tool != std::string::npos) {
          ReasoningParseResult result{current_text.substr(tool),
                                      current_text.substr(0, tool)};
          buffer_.clear();
          in_reasoning_ = false;
          accumulate_for_nonempty(result);
          return result;
        }
      }
      if (stream_reasoning_) {
        std::size_t holdback = ends_with_partial_token(current_text,
                                                       think_end_token_);
        if (!tool_start_token_.empty())
          holdback = std::max(holdback, ends_with_partial_token(
                                           current_text, tool_start_token_));
        if (!stripped_think_start_)
          holdback = std::max(holdback, ends_with_partial_token(
                                           current_text, think_start_text));
        ReasoningParseResult result;
        result.reasoning_text =
            current_text.substr(0, current_text.size() - holdback);
        buffer_ = current_text.substr(current_text.size() - holdback);
        accumulate_for_nonempty(result);
        return result;
      }
      return {};
    }

    buffer_.clear();
    return {std::move(current_text), {}};
  }

  [[nodiscard]] ReasoningParseResult finish() {
    if (!in_reasoning_) {
      ReasoningParseResult result{std::move(buffer_), {}};
      buffer_.clear();
      return result;
    }

    std::string buffer = strip_leading_think_start(buffer_);
    buffer_.clear();
    if (force_nonempty_content_) {
      ReasoningParseResult result{accumulated_reasoning_ + buffer, {}};
      accumulated_reasoning_.clear();
      return result;
    }
    return {{}, std::move(buffer)};
  }

private:
  [[nodiscard]] ReasoningParseResult
  detect_and_parse_impl(std::string_view text) const {
    const bool in_reasoning =
        in_reasoning_ || text.find(think_start_token_) != std::string_view::npos;
    if (!in_reasoning)
      return {std::string(text), {}};

    const std::string think_start_text =
        think_start_token_ + think_start_self_label_;
    while (text.starts_with(think_start_text))
      text.remove_prefix(think_start_text.size());

    const std::size_t end = text.find(think_end_token_);
    if (end == std::string_view::npos &&
        previous_content_.find(think_end_token_) == std::string::npos) {
      if (!tool_start_token_.empty()) {
        const std::size_t tool = text.find(tool_start_token_);
        if (tool != std::string_view::npos)
          return {std::string(text.substr(tool)),
                  std::string(text.substr(0, tool))};
      }
      return {{}, std::string(text)};
    }
    if (end == std::string_view::npos) {
      // think_end_token is in previous_content (continue_final_message).
      return {std::string(text), {}};
    }
    return {std::string(text.substr(end + think_end_token_.size())),
            std::string(text.substr(0, end))};
  }

  static std::size_t ends_with_partial_token(std::string_view buffer,
                                             std::string_view token) {
    const std::size_t maximum =
        std::min(buffer.size(), token.empty() ? 0 : token.size() - 1);
    for (std::size_t size = maximum; size != 0; --size)
      if (token.starts_with(buffer.substr(buffer.size() - size)))
        return size;
    return 0;
  }

  [[nodiscard]] std::string strip_leading_think_start(
      std::string_view text) const {
    const std::string start = think_start_token_ + think_start_self_label_;
    if (text.starts_with(start))
      text.remove_prefix(start.size());
    return std::string(text);
  }

  void accumulate_for_nonempty(const ReasoningParseResult &result) {
    if (!force_nonempty_content_)
      return;
    if (in_reasoning_)
      accumulated_reasoning_ += result.reasoning_text;
    else
      accumulated_reasoning_.clear();
  }

  std::string think_start_token_;
  std::string think_end_token_;
  std::string tool_start_token_;
  std::string previous_content_;
  std::string think_start_self_label_;
  std::string buffer_;
  std::string accumulated_reasoning_;
  bool in_reasoning_ = false;
  bool stream_reasoning_ = true;
  bool force_nonempty_content_ = false;
  bool stripped_think_start_ = false;
};

// The reasoning detector a --reasoning-parser name selects, configured for one
// request; the names that always run in reasoning mode force it. nullopt for a
// name with no implementation. Any model can use any registered parser.
[[nodiscard]] std::optional<ReasoningFormatDetector>
make_reasoning_detector(std::string_view name, bool force_reasoning,
                        bool stream_reasoning = true, std::string previous_content = {},
                        bool force_nonempty_content = false);
// Every registered name, in registration order.
[[nodiscard]] std::vector<std::string> reasoning_parser_names();

} // namespace qvac_grid
