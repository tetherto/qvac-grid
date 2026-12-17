#pragma once

#include "qvac_grid/speculative/ngram_corpus.h"
#include <filesystem>
#include <string_view>

namespace qvac_grid {
inline constexpr std::int32_t kNgramSeparatorToken = INT32_MIN;
using ExternalCorpusEncoder = std::function<NgramTokens(std::string_view)>;
// The returned source owns the input stream and borrows the tokenizer through
// its encoder callback.
[[nodiscard]] NgramCorpus::TokenSource iter_external_corpus_chunks(
    const std::filesystem::path&, ExternalCorpusEncoder, std::size_t max_tokens);
}  // namespace qvac_grid
