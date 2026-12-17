#pragma once

#include "qvac_grid/entrypoints/http_serving.h"
#include "qvac_grid/parser/template_manager.h"
#include "qvac_grid/utils/python_json.h"
#include "qvac_grid/parser/reasoning_parser.h"
#include "qvac_grid/multimodal/multimodal_processor.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

// The chat-completion request a model's own chat encoder reads.
struct ChatRequestView {
  const json::Value::Object *root = nullptr;  // the parsed request body
  std::string_view raw_body;                  // the body as sent (member order)
  // request.tools as the HTTP parser validated them.
  std::span<const FunctionTool> tools;
  std::string_view task;  // the request's task, validated
  // The checkpoint tokenizer, for encoders that return prompt ids.
  const Tokenizer *tokenizer = nullptr;
  // The server's --reasoning-parser / --tool-call-parser ("" when unset).
  std::string_view reasoning_parser;
  std::string_view tool_call_parser;
};

// One streamed step of a token-level chat output parser: reasoning, content,
// then tool-call pieces; the first piece of a call carries its name, later
// ones extend its arguments.
struct ChatOutputToolCallPiece {
  std::size_t index = 0;
  std::optional<std::string> name;
  std::string arguments;
};
struct ChatOutputDelta {
  std::string reasoning;
  std::string content;
  std::vector<ChatOutputToolCallPiece> tool_calls;
};
// The engine's finish_reason for the last chunk.
struct ChatOutputFinish {
  enum class Type { Stop, Length, Abort };
  Type type = Type::Stop;
  std::optional<std::uint32_t> matched_token;
  std::optional<std::string> matched_string;
};
class ChatTokenOutputParser {
public:
  virtual ~ChatTokenOutputParser() = default;
  // An intermediate engine chunk's new output ids.
  [[nodiscard]] virtual ChatOutputDelta feed(std::span<const std::uint32_t> token_ids) = 0;
  // The last chunk: its new ids (the matched stop included) and the reason.
  [[nodiscard]] virtual ChatOutputDelta finish(std::span<const std::uint32_t> token_ids,
                                               const ChatOutputFinish &finish,
                                               bool keep_matched_stop) = 0;
};
using ChatTokenOutputParserFactory = std::function<std::unique_ptr<ChatTokenOutputParser>()>;

// Model-owned prompt and ordered media, before the normal processor expands
// placeholders. The HTTP frontend submits its processed GenerationRequest.
struct ServingWarmupRequest {
  std::vector<std::uint32_t> prompt_token_ids;
  std::vector<ImageData> image_data;
};
// The startup warmup request's 32x32 image.
inline constexpr std::string_view kServerWarmupImage =
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRYhe3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpkeI77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg==";

// What the encoder resolves before the prompt is rendered.
struct ProcessedChatRequest {
  std::vector<ChatMessage> messages;
  ChatTemplateOptions options;
  // continue_final_message: the final assistant message, appended to the
  // prompt token ids.
  std::string assistant_prefix;
  // The reasoning effort handed to the encoder ("" for none).
  std::string reasoning_effort;
  // The request's require_reasoning and the reasoning parser's force_reasoning.
  bool require_reasoning = false;
  bool force_reasoning = false;
  // An encoder that tokenizes the prompt itself: the ids, and the rendered
  // prompt text. render_chat, messages and assistant_prefix are then unused.
  std::optional<std::vector<std::uint32_t>> prompt_token_ids;
  std::string prompt_text;
  // The encoder's output parser for this request: a token-id output parser per
  // choice; empty keeps the text reasoning and tool-call parsers.
  ChatTokenOutputParserFactory output_parser;
};

class ServingModelAdapter {
public:
  virtual ~ServingModelAdapter() = default;

  [[nodiscard]] virtual std::string_view architecture() const noexcept = 0;
  [[nodiscard]] virtual std::string
  render_chat(const std::vector<ChatMessage> &messages,
              const ChatTemplateOptions &options) const {
    if (!template_manager_)
      throw std::invalid_argument("no checkpoint chat template configured");
    return template_manager_->render_chat(messages, options);
  }
  void configure_chat_template(const std::filesystem::path& directory,
      std::string_view chat_template = {}, std::string_view default_kwargs = "{}") {
    template_manager_ = std::make_unique<TemplateManager>(directory, chat_template, default_kwargs);
  }
  // The template parser auto-detection reads (--chat-template or the
  // checkpoint's), nullopt without one.
  [[nodiscard]] std::optional<std::string> chat_template_source() const {
    return template_manager_ ? template_manager_->template_source() : std::nullopt;
  }
  [[nodiscard]] std::string apply_chat_defaults(std::string_view request) const {
    return template_manager_ ? template_manager_->apply_defaults(request) : std::string(request);
  }
  // Message processing for a model with its own chat encoding: validates and
  // normalizes the messages and resolves the encoder options. nullopt, the
  // default, takes the frontend's chat-template path.
  [[nodiscard]] virtual std::optional<ProcessedChatRequest>
  process_chat_request(const ChatRequestView &) const {
    return std::nullopt;
  }
  // Startup check of the configured parsers: refuses combinations the chat
  // encoding cannot serve. Throws std::invalid_argument.
  virtual void validate_parsers(std::string_view /*reasoning_parser*/,
                                std::string_view /*tool_call_parser*/) const {}
  // Replay the startup warmup request before serving: its cached prefix is
  // reused by later prompts, so it changes their numerics.
  // Model-owned preprocessing of the startup request. Keep the prompt and
  // cached prefix unchanged when reorganizing the HTTP frontend.
  [[nodiscard]] virtual std::vector<std::uint32_t>
  process_warmup_request(const std::filesystem::path &,
                         NativeTokenizerManager &tokenizer) const {
    return tokenizer.encode("The capital city of France is");
  }
  [[nodiscard]] virtual bool replays_server_warmup() const noexcept {
    return false;
  }
  // Processor availability is separate from qualified encoder/merge support.
  // PR1 constructs the former; every production adapter still rejects images.
  [[nodiscard]] virtual std::unique_ptr<MultimodalProcessor>
  create_multimodal_processor(const ServerArgs&) const { return nullptr; }
  [[nodiscard]] virtual ImageSpeculativeMode image_speculative_mode(
      std::string_view) const noexcept { return ImageSpeculativeMode::Unsupported; }
  [[nodiscard]] virtual std::string_view image_placeholder() const noexcept { return {}; }
  [[nodiscard]] virtual std::string_view video_placeholder() const noexcept { return {}; }
  [[nodiscard]] virtual ServingWarmupRequest process_server_warmup_request(
      const std::filesystem::path& model_directory,
      NativeTokenizerManager& tokenizer, bool image_serving) const {
    if (image_serving)
      throw std::invalid_argument("image serving requires a model-owned typed image startup warmup request");
    return {process_warmup_request(model_directory, tokenizer), {}};
  }
private:
  std::unique_ptr<TemplateManager> template_manager_;
};
// The serving adapter of a registry architecture (src/models/serving_registry.cpp):
// the model's chat template and its default reasoning and tool-call parsers.
// model_directory is read by adapters whose template options come from the
// checkpoint; unknown architectures are rejected.
[[nodiscard]] std::unique_ptr<ServingModelAdapter>
make_serving_model_adapter(std::string_view architecture,
                           const std::filesystem::path &model_directory = {});

} // namespace qvac_grid
