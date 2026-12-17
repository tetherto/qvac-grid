#include "qvac_grid/speculative/ngram_corpus.h"

#include "ngram.h"

#include <stdexcept>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace qvac_grid {
namespace {
sglang::ngram::Param parameters(const NgramCorpusOptions& options) {
  if (options.match_type != "BFS" && options.match_type != "PROB")
    throw std::invalid_argument("Unknown match_type: '" + options.match_type +
                                "'. Must be 'BFS' or 'PROB'.");
  sglang::ngram::Param result{};
  result.enable = true;
  result.enable_router_mode = false;
  result.max_trie_depth = options.max_trie_depth;
  result.min_bfs_breadth = options.min_bfs_breadth;
  result.max_bfs_breadth = options.max_bfs_breadth;
  result.draft_token_num = options.draft_token_num;
  result.match_type = options.match_type;
  result.external_sam_budget = options.external_sam_budget;
  result.external_corpus_max_tokens = options.external_corpus_max_tokens;
  return result;
}
}  // namespace

struct NgramCorpus::Impl {
  explicit Impl(const NgramCorpusOptions& options)
      : corpus(options.capacity, parameters(options)),
        max_tokens(options.external_corpus_max_tokens) {}
  sglang::ngram::Ngram corpus;
  std::unordered_map<std::string, std::int64_t> request_states;
  std::int64_t next_state = 0;
  mutable std::mutex bookkeeping_mutex;
  std::map<std::string, std::size_t> corpus_token_counts;
  std::size_t total_loaded = 0;
  std::size_t max_tokens;
};

NgramCorpus::NgramCorpus(const NgramCorpusOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}
NgramCorpus::~NgramCorpus() = default;
void NgramCorpus::batch_put(std::vector<NgramTokens> tokens) {
  impl_->corpus.asyncInsert(std::move(tokens));
}
void NgramCorpus::synchronize() const { impl_->corpus.synchronize(); }
NgramCorpusResult NgramCorpus::batch_get(
    std::span<const std::string> request_ids,
    const std::vector<NgramTokens>& tails,
    const std::vector<std::size_t>& total_lengths) {
  std::vector<std::int64_t> states;
  states.reserve(request_ids.size());
  for (const auto& id : request_ids) {
    auto [it, inserted] = impl_->request_states.try_emplace(id, impl_->next_state);
    if (inserted) ++impl_->next_state;
    states.push_back(it->second);
  }
  auto result = impl_->corpus.batchMatch(states, tails, total_lengths);
  return {std::move(result.token), std::move(result.mask)};
}
void NgramCorpus::erase_match_state(std::span<const std::string> request_ids) {
  std::vector<std::int64_t> states;
  for (const auto& id : request_ids) {
    auto it = impl_->request_states.find(id);
    if (it == impl_->request_states.end()) continue;
    states.push_back(it->second);
    impl_->request_states.erase(it);
  }
  if (!states.empty()) impl_->corpus.eraseMatchState(states);
}
void NgramCorpus::reset() {
  impl_->corpus.reset();
  impl_->request_states.clear();
  impl_->next_state = 0;
}
std::size_t NgramCorpus::remaining_token_budget() const {
  std::lock_guard lock(impl_->bookkeeping_mutex);
  return impl_->max_tokens - impl_->total_loaded;
}
std::size_t NgramCorpus::load_external_corpus_named(
    const std::string& corpus_id, const TokenSource& next_chunk) {
  std::size_t budget;
  {
    // The bookkeeping mutex protects this snapshot. Keep it short: the loader's
    // budget intentionally stays conservative if a corpus is removed later.
    std::lock_guard lock(impl_->bookkeeping_mutex);
    if (impl_->corpus_token_counts.contains(corpus_id))
      throw std::invalid_argument("External corpus '" + corpus_id +
          "' already exists. Remove it before adding a new corpus with the same id.");
    budget = impl_->max_tokens - impl_->total_loaded;
  }
  impl_->corpus.startExternalCorpusLoad();
  std::size_t loaded = 0;
  try {
    while (auto chunk = next_chunk()) {
      if (chunk->size() > budget - loaded)
        throw std::invalid_argument(
            "External ngram corpus exceeds the remaining token budget (" +
            std::to_string(budget) + ") after loading " + std::to_string(loaded) + " tokens.");
      loaded += chunk->size();
      impl_->corpus.appendExternalCorpusTokens(*chunk);
    }
    impl_->corpus.finishExternalCorpusLoad(corpus_id);
  } catch (...) {
    impl_->corpus.resetStagingSam();
    throw;
  }
  return loaded;
}
void NgramCorpus::commit_external_corpus_load(const std::string& corpus_id, std::size_t tokens) {
  std::lock_guard lock(impl_->bookkeeping_mutex);
  impl_->corpus_token_counts[corpus_id] = tokens;
  impl_->total_loaded += tokens;
}
void NgramCorpus::remove_external_corpus(const std::string& corpus_id) {
  impl_->corpus.removeExternalCorpus(corpus_id);
  std::lock_guard lock(impl_->bookkeeping_mutex);
  if (auto it = impl_->corpus_token_counts.find(corpus_id); it != impl_->corpus_token_counts.end()) {
    impl_->total_loaded -= it->second;
    impl_->corpus_token_counts.erase(it);
  }
}
std::map<std::string, std::int64_t> NgramCorpus::list_external_corpora() const {
  const auto entries = impl_->corpus.listExternalCorpora();
  return {entries.begin(), entries.end()};
}
}  // namespace qvac_grid
