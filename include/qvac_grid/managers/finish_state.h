#pragma once

// When a generating request finishes, why, and how many of its output tokens
// it keeps, shared by every runtime's result processing.

#include <algorithm>
#include <string_view>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "qvac_grid/model_loader/generation_config.h"
#include "qvac_grid/managers/io_struct.h"
#include "qvac_grid/sampling/stop_regex.h"

namespace qvac_grid {

// The request's stop conditions, from its resolved sampling parameters and the
// model.
struct StopCriteria {
  // sampling_params.stop_token_ids, then the model and generation-config EOS
  // ids. Ignored with ignore_eos.
  std::vector<std::int64_t> stop_token_ids;
  std::vector<std::int64_t> eos_token_ids;
  bool ignore_eos = false;
  // sampling_params.stop_strs and stop_str_max_len: the longest stop string in
  // tokens, encoded without special tokens.
  std::vector<std::string> stop_strs;
  std::int64_t stop_str_max_len = 0;
  std::vector<std::string> stop_regex_strs;
  std::vector<StopRegex> stop_regex;
  std::int64_t stop_regex_max_len = 0;
  std::int64_t max_new_tokens = 0;
  // Out-of-range ids (a NaN in the logits) finish the request.
  std::optional<std::int64_t> vocab_size;
  // A stop token before min_new_tokens does not finish the request. Where the
  // runtime applies the min_new_tokens penalizer mask, the sampler never picks
  // one before then.
  std::uint32_t min_new_tokens = 0;
};

// The stop criteria of a request with these resolved sampling parameters:
// model_eos_token_ids are the model's and generation config's EOS ids.
[[nodiscard]] StopCriteria
make_stop_criteria(const ResolvedSamplingParameters& sampling,
                   std::vector<std::int64_t> model_eos_token_ids,
                   std::int64_t max_new_tokens);

// The longest stop string in tokens, as
// tokenizer.encode(stop, add_special_tokens=False) counts them.
[[nodiscard]] std::int64_t
stop_str_max_len(const std::vector<std::string>& stop_strs,
                 const std::function<std::size_t(const std::string&)>& token_count);

// The finish reasons update_finish_state produces (FINISH_MATCHED_TOKEN,
// FINISH_MATCHED_STR, FINISH_LENGTH).
struct FinishMatch {
  enum class Kind { kMatchedToken, kMatchedStr, kLength, kAbort };
  Kind kind = Kind::kMatchedToken;
  std::optional<std::int64_t> matched_token;
  std::string matched_str;
  std::int64_t length = 0;
};

struct FinishDecision {
  FinishMatch reason;
  // Output tokens the request keeps: a speculative step can accept tokens past
  // the stop.
  std::int64_t finished_len = 0;
  // The out-of-range id at `offset` is replaced with the request's stop id (an
  // EOS id when it has one), if it has any.
  struct TokenReplacement {
    std::int64_t offset = 0;
    std::int64_t token = 0;
  };
  std::optional<TokenReplacement> replacement;
};

// The serving finish reason of a decision (FINISH_*.to_json): a matched
// token or string is a stop, a length budget a length finish.
[[nodiscard]] GenerationFinishReason generation_finish_reason(const FinishMatch& reason);

// tokenizer.decode(ids) with special tokens kept.
using TailDetokenizer = std::function<std::string(const std::vector<std::uint32_t>&)>;

// RequestManager holds an unfinished streaming event while its decoded tail can
// complete a stop string.
[[nodiscard]] inline bool check_match_stop_str_prefix(
    std::string_view tail, std::span<const std::string> stops) {
  if (tail.empty()) return false;
  for (const auto &stop : stops) {
    if (stop.empty()) continue;
    if (tail.find(stop) != std::string_view::npos) return true;
    for (std::size_t length = 1; length <= std::min(tail.size(), stop.size()); ++length)
      if (tail.substr(tail.size() - length) == std::string_view(stop).substr(0, length))
        return true;
  }
  return false;
}

// output_ids holds every generated token; the last new_accepted_len of them
// were accepted in this step. grammar_terminated is the request's grammar
// state after them. detokenize is needed only when stop_strs is not empty.
// Returns nullopt while the request continues.
[[nodiscard]] std::optional<FinishDecision>
update_finish_state(const StopCriteria& criteria,
                    std::span<const std::uint32_t> output_ids,
                    std::int64_t new_accepted_len, bool grammar_terminated,
                    const TailDetokenizer& detokenize = {});

}  // namespace qvac_grid
