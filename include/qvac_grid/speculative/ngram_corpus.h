#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace qvac_grid {
using NgramTokens = std::vector<std::int32_t>;
struct NgramCorpusOptions {
  std::size_t max_trie_depth = 18;
  std::size_t min_bfs_breadth = 1;
  std::size_t max_bfs_breadth = 8;
  std::size_t draft_token_num = 8;
  std::string match_type = "BFS";
  std::size_t capacity = 1000000;
  std::size_t external_sam_budget = 0;
  std::size_t external_corpus_max_tokens = 10000000;
};
struct NgramCorpusResult {
  NgramTokens tokens;
  // Flattened [batch, draft_token_num, draft_token_num] ancestor masks.
  std::vector<std::uint8_t> mask;
};

// Scheduler-thread request bookkeeping around the ngram_corpus C++ trie/SAM,
// compiled unchanged, and its asynchronous insert thread. External loading has
// one producer; commit bookkeeping only after joining that loader.
class NgramCorpus {
 public:
  explicit NgramCorpus(const NgramCorpusOptions& = {});
  ~NgramCorpus();
  NgramCorpus(const NgramCorpus&) = delete;
  NgramCorpus& operator=(const NgramCorpus&) = delete;

  void batch_put(std::vector<NgramTokens>);
  void synchronize() const;
  [[nodiscard]] NgramCorpusResult batch_get(
      std::span<const std::string> request_ids,
      const std::vector<NgramTokens>& tails,
      const std::vector<std::size_t>& total_lengths);
  void erase_match_state(std::span<const std::string> request_ids);
  void reset();

  using TokenSource = std::function<std::optional<NgramTokens>()>;
  [[nodiscard]] std::size_t load_external_corpus_named(
      const std::string& corpus_id, const TokenSource& next_chunk);
  void commit_external_corpus_load(const std::string& corpus_id, std::size_t tokens);
  void remove_external_corpus(const std::string& corpus_id);
  [[nodiscard]] std::map<std::string, std::int64_t> list_external_corpora() const;
  [[nodiscard]] std::size_t remaining_token_budget() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace qvac_grid
