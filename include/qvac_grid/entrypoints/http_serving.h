#pragma once

#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "qvac_grid/utils/json.h"
#include "qvac_grid/tokenization/tokenizer.h"

namespace qvac_grid {

// The request IDs of one generate request: a string rid (suffixed with `_<i>`
// per prompt in a batch) or, for a batch, one string per prompt. The caller
// supplies ordinary generated IDs for omitted/null rid values.
inline std::vector<std::string> normalize_generate_request_ids(
    const json::Value* rid, std::vector<std::string> generated, bool batch) {
  if (generated.empty() || (!batch && generated.size() != 1))
    throw std::invalid_argument("invalid request ID batch size");
  if (rid == nullptr || rid->is_null()) return generated;
  if (rid->is_string()) {
    for (std::size_t i = 0; i < generated.size(); ++i)
      generated[i] = rid->string() + (batch ? "_" + std::to_string(i) : "");
  } else if (batch && rid->is_array()) {
    if (rid->array().size() != generated.size())
      throw std::invalid_argument("rid must have one entry per prompt");
    for (std::size_t i = 0; i < generated.size(); ++i) {
      if (!rid->array()[i].is_string())
        throw std::invalid_argument("rid must contain strings");
      generated[i] = rid->array()[i].string();
    }
  } else {
    throw std::invalid_argument(batch ? "rid must be a string or a list of strings"
                                      : "rid must be a string");
  }
  if (generated.size() > 1 &&
      std::set<std::string>(generated.begin(), generated.end()).size() != generated.size())
    throw std::invalid_argument("Duplicate request IDs detected within the request");
  return generated;
}

struct ChatToolArgument {
  std::string name;
  // The checkpoint template renders strings without JSON quotes and all other
  // values as JSON. The HTTP parser resolves that distinction before handing
  // the message to the tokenizer manager.
  std::string rendered_value;
  // DeepSeek V4 renders string="true" exactly when the JSON value is a string.
  bool is_string = false;
};

struct ChatToolCall {
  std::string name;
  std::vector<ChatToolArgument> arguments;
  // OpenAI tool_call id; encoding_dsv4 reorders tool results by it.
  std::string id;
};

struct ChatMessage {
  std::string role;
  std::string content;
  std::string reasoning_content;
  std::vector<ChatToolCall> tool_calls;
  // Only meaningful for role "tool" (encoding_dsv4 tool_use_id).
  std::string tool_call_id;
  // DeepSeek-V4 quick-instruction token attached to the last user/developer.
  std::string task;
};

struct FunctionTool {
  std::string name;
  std::string serialized_json;
  std::map<std::string, std::string, std::less<>> parameter_types;
  // Retain whether the client supplied strict; it defaults to false.
  std::optional<bool> strict;
  // DeepSeek renders the function schema, not the OpenAI tool wrapper.
  std::string function_schema_json;
};

// A chat request's tool_choice: "auto", "none", "required", or a named
// function.
enum class ToolChoice { Auto, None, Required, Named };

struct ParsedToolCall {
  std::string name;
  // OpenAI represents function arguments as a JSON-encoded string.
  std::string arguments_json;
};

struct ParsedAssistantOutput {
  std::string content;
  std::string reasoning_content;
  std::vector<ParsedToolCall> tool_calls;
};

struct ParsedToolCallDelta {
  std::size_t index = 0;
  std::optional<std::string> name;
  std::string arguments;
};

struct ParsedToolStreamDelta {
  std::string content;
  std::string reasoning_content;
  std::vector<ParsedToolCallDelta> tool_calls;
};

struct ChatTemplateOptions {
  bool add_generation_prompt = true;
  bool enable_thinking = true;
  bool preserve_thinking = true;
  std::string reasoning_effort = "xhigh";
  std::vector<FunctionTool> tools;
  // Preserve arbitrary kwargs, structured content and object member order.
  std::string request_json;
  bool tokenize_only = false;
  bool remove_final_message = false;
  bool convert_final_message_to_user = false;
};

namespace detail {

inline std::string_view trim_ascii(std::string_view value) {
  while (!value.empty() && (value.front() == ' ' || value.front() == '\n' ||
                            value.front() == '\r' || value.front() == '\t'))
    value.remove_prefix(1);
  while (!value.empty() && (value.back() == ' ' || value.back() == '\n' ||
                            value.back() == '\r' || value.back() == '\t'))
    value.remove_suffix(1);
  return value;
}

inline std::string quote_json(std::string_view input) {
  return json::quote_string(input);
}

inline std::string encode_tool_parameter(std::string_view raw,
                                         std::string_view type) {
  if (!raw.empty() && raw.front() == '\n')
    raw.remove_prefix(1);
  if (!raw.empty() && raw.back() == '\n')
    raw.remove_suffix(1);
  std::string lowered(raw);
  for (char &value : lowered)
    if (value >= 'A' && value <= 'Z')
      value += 'a' - 'A';
  if (lowered == "null")
    return "null";
  if (type == "integer" || type.starts_with("int") ||
      type.starts_with("uint") || type.starts_with("long") ||
      type.starts_with("short") || type.starts_with("unsigned")) {
    const std::string_view numeric = trim_ascii(raw);
    std::int64_t value = 0;
    const auto [end, error] =
        std::from_chars(numeric.data(), numeric.data() + numeric.size(), value);
    if (error == std::errc{} && end == numeric.data() + numeric.size())
      return std::to_string(value);
  } else if (type == "number" || type.starts_with("num") ||
             type.starts_with("float")) {
    if (!raw.empty()) {
      char *end = nullptr;
      const std::string owned(trim_ascii(raw));
      errno = 0;
      const double value = std::strtod(owned.c_str(), &end);
      if (errno == 0 && end == owned.c_str() + owned.size()) {
        const bool preserve_float =
            owned.find_first_of(".eE") != std::string::npos;
        if (!preserve_float &&
            value >= static_cast<double>(
                         std::numeric_limits<std::int64_t>::min()) &&
            value < 9223372036854775808.0 &&
            static_cast<double>(static_cast<std::int64_t>(value)) == value)
          return std::to_string(static_cast<std::int64_t>(value));
        char buffer[64];
        const auto [number_end, error] = std::to_chars(
            buffer, buffer + sizeof(buffer), value, std::chars_format::general);
        if (error == std::errc{}) {
          std::string result(buffer, number_end);
          if (preserve_float && result.find_first_of(".eE") == std::string::npos)
            result += ".0";
          return result;
        }
      }
    }
  } else if (type == "boolean" || type == "bool" || type == "binary") {
    return lowered == "true" ? "true" : "false";
  } else if (type == "object" || type == "array" || type == "arr" ||
             type.starts_with("dict") || type.starts_with("list")) {
    try {
      const auto value = json::parse(raw);
      if ((type == "object" || type.starts_with("dict")) ? value.is_object()
                                                         : value.is_array())
        return std::string(raw);
    } catch (...) {
    }
  }
  return quote_json(raw);
}

} // namespace detail

// Serving-side tokenizer manager. The HTTP layer performs validation and
// admission separately; this class owns all text-to-token conversion;
// TemplateManager owns checkpoint chat formatting.
class NativeTokenizerManager final {
public:
  explicit NativeTokenizerManager(const std::filesystem::path &model_directory)
      : tokenizer_(model_directory) {}

  // Tokenizer::encode is const and thread-safe: concurrent requests encode in
  // parallel (a burst of long prompts otherwise serializes here).
  [[nodiscard]] std::vector<std::uint32_t> encode(std::string_view text) const {
    return tokenizer_.encode(text);
  }

  // The tokenizer itself; its const methods are thread-safe.
  [[nodiscard]] const Tokenizer &tokenizer() const noexcept { return tokenizer_; }


private:
  Tokenizer tokenizer_;
};

// Serving-side detokenizer manager. Each request retains its emitted prefix so
// streamed UTF-8 is derived from the complete token sequence and never split at
// an invalid byte boundary.
class NativeDetokenizerManager final {
public:
  explicit NativeDetokenizerManager(
      const std::filesystem::path &model_directory)
      : tokenizer_(model_directory) {}

  [[nodiscard]] std::string decode(const std::vector<std::uint32_t> &token_ids,
                                   bool skip_special_tokens = false) {
    std::lock_guard lock(mutex_);
    return tokenizer_.decode(token_ids, skip_special_tokens);
  }

  [[nodiscard]] std::string decode(std::span<const std::uint32_t> token_ids,
                                   bool skip_special_tokens = false) {
    std::lock_guard lock(mutex_);
    return tokenizer_.decode(token_ids, skip_special_tokens);
  }

  [[nodiscard]] std::string
  decode_delta(const std::vector<std::uint32_t> &accumulated_token_ids,
               std::string &emitted_text, bool skip_special_tokens = false) {
    std::string complete = decode(accumulated_token_ids, skip_special_tokens);
    std::string delta;
    if (complete.starts_with(emitted_text)) {
      delta = complete.substr(emitted_text.size());
    } else {
      // This is only reachable for a tokenizer whose decoding is not prefix
      // stable. Emit the corrected complete string instead of corrupt UTF-8.
      delta = complete;
    }
    emitted_text = std::move(complete);
    return delta;
  }

private:
  Tokenizer tokenizer_;
  std::mutex mutex_;
};

} // namespace qvac_grid
