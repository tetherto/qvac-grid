#pragma once
#include "qvac_grid/constrained/base_grammar_backend.h"

namespace qvac_grid {
// XGrammar backend: the xgrammar C++ compiler and fresh matchers.
class XGrammarGrammarBackend final : public BaseGrammarBackend {
public:
  XGrammarGrammarBackend(const std::filesystem::path& model_directory,
                          std::vector<std::int64_t> stop_token_ids,
                          std::int64_t vocabulary_size);
};
} // namespace qvac_grid
