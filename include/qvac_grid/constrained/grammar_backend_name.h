#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

namespace qvac_grid {
inline void validate_grammar_backend(std::string_view name) {
  if (!name.empty() && name != "xgrammar")
    throw std::invalid_argument("--grammar-backend " + std::string(name) +
                                " is not supported; available backend: xgrammar");
}
} // namespace qvac_grid
