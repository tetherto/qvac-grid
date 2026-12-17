#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace qvac_grid {
class Tokenizer;
// Resolves the DFLASH mask token id. Startup-only; borrows the target
// tokenizer, whose special-token table may grow, but never resizes embeddings.
std::int64_t resolve_dflash_mask_token_id(const std::string& mask_token,
    std::optional<std::int64_t> override_id, std::int64_t vocab_size,
    Tokenizer* tokenizer);
}  // namespace qvac_grid
