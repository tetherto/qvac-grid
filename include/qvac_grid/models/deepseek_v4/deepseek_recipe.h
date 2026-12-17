#pragma once

// DeepSeek V4 chat prompts and output parsing through the deepseek-recipe
// 0.2.0 package:
//
// - deepseek_recipe:: is a C++ port of the parts of deepseek-recipe that the
//   DeepSeek V4 chat path runs (Copyright (c) 2026 DeepSeek, MIT License;
//   kernels/licenses/deepseek-recipe.txt): the Chat Completions
//   request conversion (protocol/openai/chat_completion/request/convert.rs and
//   the validation it calls), the DeepSeek V4 prompt encoding
//   (deepseek-recipe-encoding v4/dsv4.rs, v4/mod.rs, tokenizer.rs) and the
//   streaming output parser (stream/decoder.rs, output_parser.rs,
//   processor.rs, chat_completion chunk_generator.rs).
// - DeepSeekRecipe (prompt rendering) and DeepSeekRecipeOutputParser (output
//   parsing) are the serving glue around it.
//
// The chat encoding adapter is DeepseekV4ServingModelAdapter
// (deepseek_v4_serving_model_adapter.h).

#include "qvac_grid/tokenization/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid::deepseek_recipe {

// A JSON value with insertion-ordered objects (serde_json with
// preserve_order) and serde_json's number kinds.
class Json {
public:
  enum class Kind { Null, Bool, Int, UInt, Float, String, Array, Object };
  using Member = std::pair<std::string, Json>;

  Json() = default;
  static Json null() { return Json(); }
  static Json boolean(bool value);
  static Json integer(std::int64_t value);
  static Json unsigned_integer(std::uint64_t value);
  static Json floating(double value);
  static Json string(std::string value);
  static Json array(std::vector<Json> values = {});
  static Json object(std::vector<Member> members = {});

  [[nodiscard]] Kind kind() const noexcept { return kind_; }
  [[nodiscard]] bool is_null() const noexcept { return kind_ == Kind::Null; }
  [[nodiscard]] bool is_bool() const noexcept { return kind_ == Kind::Bool; }
  [[nodiscard]] bool is_number() const noexcept {
    return kind_ == Kind::Int || kind_ == Kind::UInt || kind_ == Kind::Float;
  }
  [[nodiscard]] bool is_string() const noexcept { return kind_ == Kind::String; }
  [[nodiscard]] bool is_array() const noexcept { return kind_ == Kind::Array; }
  [[nodiscard]] bool is_object() const noexcept { return kind_ == Kind::Object; }
  [[nodiscard]] bool as_bool() const;
  [[nodiscard]] std::int64_t as_int() const;
  [[nodiscard]] std::uint64_t as_uint() const;
  [[nodiscard]] double as_float() const;
  [[nodiscard]] const std::string &as_string() const;
  [[nodiscard]] const std::vector<Json> &as_array() const;
  [[nodiscard]] std::vector<Json> &as_array();
  [[nodiscard]] const std::vector<Member> &as_object() const;
  [[nodiscard]] std::vector<Member> &as_object();
  // The member named `key`, or nullptr (objects only).
  [[nodiscard]] const Json *find(std::string_view key) const;
  [[nodiscard]] Json *find(std::string_view key);
  // Inserts or replaces `key`, keeping an existing member's position.
  void set(std::string key, Json value);
  void erase(std::string_view key);

private:
  Kind kind_ = Kind::Null;
  bool bool_ = false;
  std::int64_t int_ = 0;
  std::uint64_t uint_ = 0;
  double float_ = 0.0;
  std::string string_;
  std::vector<Json> array_;
  std::vector<Member> object_;
};

// json.loads(text) followed by deepseek-recipe's python_to_json: Python
// integers become Int (or UInt above the int64 range; larger ones are
// rejected), Python floats become Float, a duplicate key keeps its first
// position and its last value. Throws std::invalid_argument.
[[nodiscard]] Json parse_python_json(std::string_view text);
// serde_json::from_str with preserve_order: "-0" is a float, integers beyond
// u64/i64 become floats, lone surrogates are rejected. Throws
// std::invalid_argument.
[[nodiscard]] Json parse_serde_json(std::string_view text);
// deepseek_recipe_core::json::stringify_spaced: serde_json's serialization
// (the zmij crate's shortest round-trip floats, ensure_ascii off) with ", "
// and ": " separators.
[[nodiscard]] std::string stringify_spaced(const Json &value);
// json.dumps(value, ensure_ascii=False, separators=(",", ":")) of a Python
// value (pre_normalize's tool-call arguments).
[[nodiscard]] std::string python_dumps_compact(const Json &value);
// Python repr() of a JSON scalar or container, as an f-string's !r prints it.
[[nodiscard]] std::string python_repr(const Json &value);

// A rendered prompt: its text and the byte ranges of the explicit special
// tokens in it (core prompt.rs Prompt). Special-token spellings outside the
// ranges are plain text.
struct Prompt {
  std::string text;
  std::vector<std::pair<std::size_t, std::size_t>> special_ranges;

  void push_plain(std::string_view plain) { text += plain; }
  void push_special(std::string_view token);
  void append(const Prompt &other);
  [[nodiscard]] bool empty() const noexcept { return text.empty(); }
};

// The error deepseek-recipe's conversion returns (ConversionError) or its
// request deserialization raises; the server answers both with HTTP 400 and
// this message.
class ConversionError final : public std::invalid_argument {
public:
  using std::invalid_argument::invalid_argument;
};

enum class ReasoningEffort { Low, High, Xhigh, Max };
enum class ModelVersion { V4, V41 };
enum class ToolChoice { Auto, Required, None };
enum class ThinkingInitialStage { ReasoningStart, ReasoningContinuation, ContentContinuation };

struct ToolDefinition {
  std::string name;
  std::optional<std::string> description;
  Json parameters;
  std::optional<bool> strict;
};

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments;
};

// core messages.rs InputMessage.
struct InputMessage {
  enum class Role { System, User, Assistant, Tool, LatestReminder };
  Role role = Role::User;
  Prompt content;  // System, User, Tool
  // Assistant: plain content, reasoning content, tool calls and prefix.
  std::string assistant_content;
  std::optional<std::string> reasoning_content;
  std::optional<std::vector<ToolCall>> tool_calls;
  bool prefix = false;
  std::optional<std::string> tool_call_id;  // Tool
  std::string reminder;                     // LatestReminder
};

struct ResponseFormat {
  enum class Kind { Text, JsonObject, JsonSchema, Regex };
  Kind kind = Kind::Text;
  Json schema;
};

struct Conversation {
  std::vector<InputMessage> messages;
  bool thinking_mode = true;
  std::vector<ToolDefinition> tools;
  ToolChoice tool_choice = ToolChoice::Auto;
  std::optional<ReasoningEffort> reasoning_effort;
  ResponseFormat response_format;
};

struct ConvertedRequest {
  Conversation conversation;
  // ParsingOptions.thinking_initial_stage (nullopt outside thinking mode).
  std::optional<ThinkingInitialStage> thinking_initial_stage;
};

// Chat Completions request conversion for the DeepSeek-V4-Pro model version:
// deserialization and validation of the request body, then conversion. Throws
// ConversionError ("invalid request body: ..." for a deserialization failure).
[[nodiscard]] ConvertedRequest convert_chat_completion(const Json &body,bool image_support=false);

// Renders a conversation as a DeepSeek V4 or V4.1 prompt.
[[nodiscard]] Prompt render_dsv4(const Conversation &conversation);
[[nodiscard]] Prompt render_dsv41(const Conversation &conversation,
                                 std::optional<int> effort_budget = {});

// The prompt's ids: each plain region encoded without the added vocabulary,
// each special range as its added-token id.
[[nodiscard]] std::vector<std::uint32_t> encode_prompt(const Tokenizer &tokenizer,
                                                       const Prompt &prompt);

// One streamed piece of a tool call's arguments; the first piece of a call
// carries its name.
struct ToolCallDelta {
  std::size_t index = 0;
  std::string arguments;
  std::optional<std::string> name;
};

// What one feed/finish yields.
struct OutputDelta {
  std::string reasoning;
  std::string content;
  std::vector<ToolCallDelta> tool_calls;
  void merge(OutputDelta other);
};

struct ParsingOptions {
  bool parse_tool_calls = true;
  bool parse_json_output = false;
  std::optional<ThinkingInitialStage> thinking_initial_stage;
};

// The finish of the engine's last chunk (the finish_reason dict).
struct FinishReason {
  enum class Type { Stop, Length, Abort };
  Type type = Type::Stop;
  std::optional<std::uint32_t> matched_token;
  std::optional<std::string> matched_string;
};

// The recipe renderer for chat_encoding_spec "dsv4".
class DeepSeekRecipe {
public:
  explicit DeepSeekRecipe(const Tokenizer &tokenizer, ModelVersion version = ModelVersion::V4);

  // encode(body, task=...): pre_normalize, recipe conversion and rendering,
  // the prompt ids, then the quick-instruction task splice. `text`, when
  // given, receives recipe's rendered prompt (before the task splice).
  [[nodiscard]] std::vector<std::uint32_t> encode(const Json &body, std::string_view task,
                                                  std::string *text = nullptr,
                                                  std::optional<int> effort_budget = {}) const;
  // parse_start(thinking=..., task=..., continued=...).
  [[nodiscard]] std::optional<ThinkingInitialStage>
  parse_start(bool thinking, std::string_view task, const Json *continued) const;
  // encode_text: the checkpoint tokenizer's encode(add_special_tokens=False).
  [[nodiscard]] std::vector<std::uint32_t> encode_text(std::string_view text) const;
  [[nodiscard]] const Tokenizer &tokenizer() const noexcept { return tokenizer_; }

private:
  const Tokenizer &tokenizer_;
  ModelVersion version_;
};

// Parses one choice's output, fed the engine's token ids.
class DeepSeekRecipeOutputParser {
public:
  struct Options {
    std::optional<ThinkingInitialStage> thinking_stage;
    bool parse_tool_calls = false;
    bool parse_json_output = false;
    bool separate_reasoning = true;
    bool stream_reasoning = true;
    std::vector<std::string> stop;
  };
  DeepSeekRecipeOutputParser(const Tokenizer &tokenizer, const Options &options);
  ~DeepSeekRecipeOutputParser();
  DeepSeekRecipeOutputParser(const DeepSeekRecipeOutputParser &) = delete;
  DeepSeekRecipeOutputParser &operator=(const DeepSeekRecipeOutputParser &) = delete;

  [[nodiscard]] OutputDelta feed(std::span<const std::uint32_t> token_ids);
  // The last engine chunk: its ids, less the matched stop, and its reason.
  [[nodiscard]] OutputDelta finish(std::span<const std::uint32_t> token_ids,
                                   const FinishReason &finish_reason,
                                   bool keep_matched_stop = false);
  [[nodiscard]] std::size_t num_consumed_tokens() const noexcept { return consumed_; }

private:
  class Processor;
  [[nodiscard]] std::vector<std::uint32_t> release_pending_ids();
  [[nodiscard]] std::vector<std::uint32_t> cut_at_stop_string(std::vector<std::uint32_t> ids,
                                                              const std::string &stop,
                                                              bool keep_stop) const;
  [[nodiscard]] OutputDelta deltas(const std::vector<OutputDelta> &chunks,
                                   const std::vector<bool> &finish_chunks);

  const Tokenizer &tokenizer_;
  std::unique_ptr<Processor> processor_;
  bool reasoning_as_content_ = false;
  bool hold_reasoning_ = false;
  std::string held_reasoning_;
  std::size_t stop_hold_chars_ = 0;
  std::vector<std::uint32_t> pending_ids_;
  std::size_t consumed_ = 0;
};

// String::from_utf8_lossy: each maximal invalid subsequence becomes U+FFFD.
[[nodiscard]] std::string utf8_lossy(std::string_view bytes);

}  // namespace qvac_grid::deepseek_recipe
