#include "qvac_grid/speculative/external_corpus.h"
#include "qvac_grid/utils/json.h"

#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace qvac_grid {
NgramCorpus::TokenSource iter_external_corpus_chunks(const std::filesystem::path& path,
    ExternalCorpusEncoder encode, std::size_t max_tokens) {
  if (!std::filesystem::is_regular_file(path))
    throw std::invalid_argument("External ngram corpus path does not exist: " + path.string());
  if (!encode) throw std::invalid_argument("A tokenizer is required to load an external ngram corpus.");
  if (max_tokens == 0) throw std::invalid_argument("External ngram corpus max tokens must be positive.");
  struct Stream {
    std::ifstream file;
    ExternalCorpusEncoder encode;
    std::size_t max_tokens, line = 0, total = 0, offset = 0;
    bool previous = false;
    NgramTokens document;
  };
  auto state = std::make_shared<Stream>();
  state->file.open(path);
  if (!state->file) throw std::invalid_argument("Could not open " + path.string());
  state->encode = std::move(encode);
  state->max_tokens = max_tokens;
  return [state]() -> std::optional<NgramTokens> {
    auto& s = *state;
    while (s.offset == s.document.size()) {
      std::string line;
      if (!std::getline(s.file, line)) return std::nullopt;
      ++s.line;
      if (line.find_first_not_of(" \t\r\n") == std::string::npos) continue;
      json::Value record;
      try { record = json::parse(line); }
      catch (const std::exception& error) {
        throw std::invalid_argument("Invalid JSON in external ngram corpus at line " +
            std::to_string(s.line) + ": " + error.what());
      }
      if (!record.is_string()) throw std::invalid_argument("Invalid external ngram corpus record at line " +
          std::to_string(s.line) + ": expected a JSON string.");
      auto document = s.encode(record.string());
      if (document.empty()) continue;
      const auto separator = static_cast<std::size_t>(s.previous);
      if (document.size() > s.max_tokens - s.total || separator > s.max_tokens - s.total - document.size())
        throw std::invalid_argument("External ngram corpus exceeds the configured token limit (" +
            std::to_string(s.max_tokens) + ") at line " + std::to_string(s.line) + " after loading " +
            std::to_string(s.total) + " tokens.");
      s.total += document.size() + separator;
      if (s.previous) document.insert(document.begin(), kNgramSeparatorToken);
      s.previous = true;
      s.document = std::move(document);
      s.offset = 0;
    }
    const auto count = std::min<std::size_t>(4096, s.document.size() - s.offset);
    NgramTokens chunk(s.document.begin() + s.offset, s.document.begin() + s.offset + count);
    s.offset += count;
    return chunk;
  };
}
}  // namespace qvac_grid
