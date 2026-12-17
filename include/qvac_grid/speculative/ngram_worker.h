#pragma once

#include "qvac_grid/speculative/ngram_corpus.h"
#include "qvac_grid/speculative/request_view.h"

#include <set>

namespace qvac_grid {

// NGRAMWorker's host-side request view. Cache-padding identities never enter
// this view: the scheduler supplies origin_input_ids_unpadded.
using NgramRequestView = SpeculativeRequestView;

// The preceding NgramVerifyInput relay, in the current batch's row order.
// Counts include the bonus token. Ignored for rows with no pending result.
struct NgramAcceptedTokens {
  std::span<const std::int32_t> tokens;
  std::span<const std::size_t> lengths;
};

struct NgramDraftBatch {
  NgramCorpusResult tree;
  std::vector<NgramTokens> tails;
  std::vector<std::size_t> total_lengths;
};

// Host stages of NGRAMWorker. The serving worker owns one instance, independent
// of target model/draft weights or KV storage. Preparation synchronizes
// preceding inserts; only a successful verify queues the current pre-verify
// tails and retires departed request match states.
class NgramDraftState {
 public:
  explicit NgramDraftState(NgramCorpusOptions);
  [[nodiscard]] NgramDraftBatch prepare_draft_tokens(
      std::span<const NgramRequestView>, NgramAcceptedTokens = {});
  void update_ngram_corpus();
  void clear_cache_pool();
  [[nodiscard]] NgramCorpus& corpus() noexcept { return corpus_; }

 private:
  NgramCorpusOptions options_;
  NgramCorpus corpus_;
  std::set<std::string> prev_decode_rids_;
  std::vector<std::string> staged_rids_;
  std::vector<NgramTokens> staged_tails_;
  bool prepared_ = false;
};

// Host grammar links of the draft tree. Positions and device retrieve indices
// remain the reconstruct_indices kernel's job.
struct NgramTreeLinks {
  std::vector<std::int64_t> next_token, next_sibling;
};
[[nodiscard]] NgramTreeLinks derive_ngram_tree_links(
    std::span<const std::uint8_t> mask, std::size_t batch_size,
    std::size_t draft_token_num);

}  // namespace qvac_grid
