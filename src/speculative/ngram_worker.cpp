#include "qvac_grid/speculative/ngram_worker.h"

#include <algorithm>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
namespace {
// The last n tokens of input and output, including the output-side pending
// acceptance.
NgramTokens tail(std::span<const std::int64_t> input,
                 std::span<const std::int64_t> output,
                 std::span<const std::int32_t> pending, std::size_t n) {
  NgramTokens result;
  result.reserve(n);
  const auto append = [&](auto values) {
    const auto count = std::min(n - result.size(), values.size());
    // The corpus takes int32 tokens. Conversion is confined to the bounded
    // suffix; prompt/output histories stay borrowed and wide.
    result.insert(result.begin(), values.end() - count, values.end());
  };
  append(pending);
  append(output);
  append(input);
  return result;
}
}  // namespace

NgramDraftState::NgramDraftState(NgramCorpusOptions options)
    : options_(std::move(options)), corpus_(options_) {}

NgramDraftBatch NgramDraftState::prepare_draft_tokens(
    std::span<const NgramRequestView> requests, NgramAcceptedTokens previous) {
  const auto bs = requests.size(), width = options_.draft_token_num;
  const bool pending = std::any_of(requests.begin(), requests.end(),
      [](const auto& r) { return r.inflight_steps > 1; });
  if (pending && (previous.lengths.size() != bs ||
                  previous.tokens.size() != bs * width))
    throw std::invalid_argument("NGRAM pending acceptance does not match batch rows");

  std::vector<std::string> ids;
  NgramDraftBatch result;
  ids.reserve(bs);
  result.tails.reserve(bs);
  result.total_lengths.reserve(bs);
  for (std::size_t i = 0; i < bs; ++i) {
    const auto& r = requests[i];
    const auto count = r.inflight_steps > 1 ? previous.lengths[i] : 0;
    if (count > width)
      throw std::invalid_argument("NGRAM acceptance exceeds draft width");
    const auto accepted = count ? previous.tokens.subspan(i * width, count)
                                : std::span<const std::int32_t>{};
    ids.emplace_back(r.rid);
    result.tails.push_back(tail(r.origin_input_ids_unpadded, r.output_ids,
                                accepted, options_.max_trie_depth));
    result.total_lengths.push_back(
        r.origin_input_ids_unpadded.size() + r.output_ids.size() + count);
  }
  corpus_.synchronize();
  result.tree = corpus_.batch_get(ids, result.tails, result.total_lengths);
  if (result.tree.tokens.size() != bs * width)
    throw std::logic_error("NGRAM corpus returned an invalid draft count");
  staged_rids_ = std::move(ids);
  staged_tails_ = result.tails;
  prepared_ = true;
  return result;
}

void NgramDraftState::update_ngram_corpus() {
  if (!prepared_) throw std::logic_error("NGRAM corpus update requires draft preparation");
  corpus_.batch_put(std::move(staged_tails_));
  std::set<std::string> current(staged_rids_.begin(), staged_rids_.end());
  std::vector<std::string> departed;
  std::set_difference(prev_decode_rids_.begin(), prev_decode_rids_.end(),
      current.begin(), current.end(), std::back_inserter(departed));
  if (!departed.empty()) corpus_.erase_match_state(departed);
  prev_decode_rids_ = std::move(current);
  staged_rids_.clear();
  prepared_ = false;
}

void NgramDraftState::clear_cache_pool() {
  corpus_.reset();
  prev_decode_rids_.clear();
  staged_rids_.clear();
  staged_tails_.clear();
  prepared_ = false;
}

NgramTreeLinks derive_ngram_tree_links(std::span<const std::uint8_t> mask,
    std::size_t bs, std::size_t width) {
  if (!width || width > std::numeric_limits<std::size_t>::max() / width ||
      bs > std::numeric_limits<std::size_t>::max() / (width * width) ||
      mask.size() != bs * width * width)
    throw std::invalid_argument("NGRAM ancestor mask shape mismatch");
  NgramTreeLinks result{std::vector<std::int64_t>(bs * width, -1),
                         std::vector<std::int64_t>(bs * width, -1)};
  for (std::size_t b = 0; b < bs; ++b) {
    std::vector<std::int64_t> earliest_child(width, -1);
    for (std::size_t i = width; i-- > 0;) {
      const auto offset = b * width + i;
      result.next_token[offset] = earliest_child[i];
      for (std::size_t j = i; j-- > 0;) {
        if (!mask[(b * width + i) * width + j]) continue;
        result.next_sibling[offset] = earliest_child[j];
        earliest_child[j] = static_cast<std::int64_t>(i);
        break;
      }
    }
  }
  return result;
}
}  // namespace qvac_grid
