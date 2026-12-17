#include "qvac_grid/sampling/grammar_accept.h"

#include <iomanip>
#include <iostream>
#include <sstream>

struct Grammar {
  int reject, stop;
  bool done = false;
  std::vector<std::uint32_t> accepted;
  void accept(std::uint32_t token) {
    if (done) return;
    if (static_cast<int>(token) == reject)
      throw qvac_grid::GrammarAcceptError(
          qvac_grid::grammar_rejected_token_message(token, accepted, "test grammar"));
    accepted.push_back(token);
    done = static_cast<int>(token) == stop;
  }
  bool terminated() const { return done; }
};

int main() {
  // Catch only matcher rejection, never a programming/resource exception.
  struct BrokenGrammar {
    void accept(std::uint32_t) { throw std::logic_error("unexpected"); }
  } broken;
  bool propagated = false;
  try { qvac_grid::accept_grammar_token(broken, 0); }
  catch (const std::logic_error&) { propagated = true; }
  if (!propagated) return 2;
  char mode;
  int reject, stop, count;
  while (std::cin >> mode >> reject >> stop >> count) {
    Grammar grammar{reject, stop};
    std::vector<std::uint32_t> tokens(count);
    for (auto& token : tokens) std::cin >> token;
    std::optional<std::string> error;
    if (mode == 'P') {
      error = qvac_grid::accept_grammar_token(grammar, tokens.at(0));
    } else {
      auto result = qvac_grid::accept_grammar_tokens(&grammar, std::move(tokens));
      tokens = std::move(result.tokens);
      error = std::move(result.error);
    }
    std::cout << tokens.size();
    for (auto token : tokens) std::cout << ' ' << token;
    if (error) {
      const auto finish = qvac_grid::grammar_accept_finish(*error);
      if (finish.kind != qvac_grid::FinishReason::Kind::kAbort) return 3;
      std::ostringstream hex;
      for (unsigned char c : finish.message)
        hex << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(c);
      std::cout << ' ' << *finish.status_code << ' ' << hex.str() << ' ' << *finish.err_type;
    } else {
      std::cout << " 0 - -";
    }
    std::cout << '\n';
  }
}
