#pragma once

#include "qvac_grid/utils/json.h"
#include "qvac_grid/tokenization/tokenizer.h"

#include <functional>

namespace qvac_grid {
// The normalized tokenize-request values passed to chat serving.
[[nodiscard]] json::Value normalize_tokenize_chat_request(const json::Value& request);

// Tokenization serving. Chat formatting is supplied by serving_chat so
// generation and tokenization share its processor.
using ChatTokenizer = std::function<std::vector<std::uint32_t>(const json::Value&)>;

// FastAPI's JSON-body errors precede public request-schema validation.
[[nodiscard]] json::Value parse_tokenize_body(std::string_view body, bool tokenize);

// The error response keeps the handler's status and type.
class ServingTokenizeError final : public std::runtime_error {
public:
  ServingTokenizeError(int status, std::string type, std::string message)
      : std::runtime_error(std::move(message)), status(status), type(std::move(type)) {}
  int status;
  std::string type;
};

class OpenAIServingTokenize final {
public:
  // vocab_size is the model's (hf_text_config.vocab_size); detokenize
  // rejects IDs outside [0, vocab_size). 0 when unknown: no upper bound.
  OpenAIServingTokenize(const Tokenizer& tokenizer,
                       const std::filesystem::path& model_directory,
                       std::int64_t context_length, std::int64_t vocab_size);
  [[nodiscard]] std::string tokenize(const json::Value& request,
                                     const ChatTokenizer& chat_tokenize) const;
  [[nodiscard]] std::string detokenize(const json::Value& request) const;

private:
  const Tokenizer& tokenizer_;
  std::int64_t vocab_size_;
  std::string max_model_len_ = "-1";
};

} // namespace qvac_grid
