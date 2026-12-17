#pragma once

#include "qvac_grid/scheduler/scheduler.h"

#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

// XGrammar's false AcceptToken result, which batch result processing catches
// per request. Other failures must still propagate.
class GrammarAcceptError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

inline std::string grammar_rejected_token_message(
    std::uint32_t token, std::span<const std::uint32_t> accepted,
    const std::string& key) {
  std::string message = "Tokens not accepted: " + std::to_string(token) +
                        "\nAccepted tokens: [";
  for (std::size_t i = 0; i < accepted.size(); ++i)
    message += (i ? ", " : "") + std::to_string(accepted[i]);
  return message + "]\nKey string: " + key;
}

template <class Grammar>
std::optional<std::string> accept_grammar_token(Grammar& grammar,
                                               std::uint32_t token) {
  try {
    grammar.accept(token);
  } catch (const GrammarAcceptError& error) {
    return "Grammar accept_token failed: " + std::string(error.what());
  }
  return std::nullopt;
}

inline FinishReason grammar_accept_finish(const std::string& message) {
  return {FinishReason::Kind::kAbort, message, std::nullopt, 500, "InternalServerError"};
}

struct GrammarAcceptedTokens {
  std::vector<std::uint32_t> tokens;
  std::optional<std::string> error;
};

// A failed token is excluded; a terminating token is retained. The caller
// commits only this prefix to the speculative KV pool.
template <class Grammar>
GrammarAcceptedTokens accept_grammar_tokens(
    Grammar* grammar, std::vector<std::uint32_t> tokens) {
  GrammarAcceptedTokens result{std::move(tokens), std::nullopt};
  if (!grammar) return result;
  std::size_t kept = 0;
  for (const auto token : result.tokens) {
    result.error = accept_grammar_token(*grammar, token);
    if (result.error) break;
    ++kept;
    if (grammar->terminated()) break;
  }
  result.tokens.resize(kept);
  return result;
}

}  // namespace qvac_grid
