#include "qvac_grid/speculative/dflash_tokenizer.h"
#include "qvac_grid/tokenization/tokenizer.h"
#include <stdexcept>

namespace qvac_grid {
namespace {
std::string repr(const std::string& value) {
  const char quote = value.find('\'') != std::string::npos && value.find('"') == std::string::npos ? '"' : '\'';
  std::string result(1, quote);
  constexpr char hex[] = "0123456789abcdef";
  for (unsigned char c : value) {
    if (c == quote || c == '\\') { result += '\\'; result += c; }
    else if (c == '\n') result += "\\n";
    else if (c == '\r') result += "\\r";
    else if (c == '\t') result += "\\t";
    else if (c < 32 || c == 127) { result += "\\x"; result += hex[c >> 4]; result += hex[c & 15]; }
    else result += c;
  }
  return result + quote;
}
}

std::int64_t resolve_dflash_mask_token_id(const std::string& mask_token,
    std::optional<std::int64_t> override_id, std::int64_t vocab_size, Tokenizer* tokenizer) {
  if (mask_token.empty())
    throw std::invalid_argument("DFLASH mask_token must be a non-empty string, got ''.");
  const auto check_bound = [&](std::int64_t id) {
    if (id >= vocab_size)
      throw std::invalid_argument("DFLASH mask_token_id is outside the target vocab size. mask_token_id=" +
          std::to_string(id) + ", vocab_size=" + std::to_string(vocab_size) +
          ". This likely means mask_token=" + repr(mask_token) +
          " requires vocab expansion beyond the model's embedding size. "
          "DFLASH does not resize target embeddings.");
  };
  if (override_id) {
    check_bound(*override_id);
    if (tokenizer) {
      const auto from_vocab = tokenizer->token_id(mask_token);
      if (from_vocab && *from_vocab != *override_id)
        throw std::invalid_argument("DFLASH config mismatch: dflash_config.mask_token_id conflicts with tokenizer vocab id "
            "for dflash_config.mask_token. mask_token=" + repr(mask_token) +
            ", mask_token_id=" + std::to_string(*override_id) +
            ", tokenizer_vocab_id=" + std::to_string(*from_vocab) + ".");
    }
    // The config parser rejects negative overrides before reaching this method;
    // the method itself does not add another lower-bound check.
    return *override_id;
  }
  if (!tokenizer)
    throw std::runtime_error("DFLASH requires tokenizer initialization when dflash_config.mask_token_id is not set "
        "(skip_tokenizer_init is not supported in this mode).");
  std::optional<std::uint32_t> id;
  if (tokenizer->special_token("mask_token") == mask_token)
    id = tokenizer->special_token_id("mask_token");
  if (!id) id = tokenizer->token_id(mask_token);
  if (!id) id = tokenizer->set_special_token("mask_token", mask_token);
  check_bound(*id);
  return *id;
}
}  // namespace qvac_grid
