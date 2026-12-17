#include "qvac_grid/managers/finish_state.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
namespace {

bool contains(const std::vector<std::int64_t>& ids, std::int64_t id) {
  return std::find(ids.begin(), ids.end(), id) != ids.end();
}

// The decoded window covers the longest stop string plus every token accepted
// this step, so an early stop is not missed.
std::int64_t stop_match_tail_len(const StopCriteria& criteria, std::int64_t output_len,
                                 std::int64_t new_accepted_len) {
  const std::int64_t max_len_tail_str = std::min(output_len,
      std::max(criteria.stop_str_max_len, criteria.stop_regex_max_len)) + 1;
  return std::min(max_len_tail_str + std::max<std::int64_t>(new_accepted_len - 1, 0),
                  output_len);
}

std::vector<std::uint32_t> slice(std::span<const std::uint32_t> ids, std::int64_t begin,
                                 std::int64_t end) {
  return {ids.begin() + begin, ids.begin() + end};
}

// The shortest prefix of the new tokens whose window contains the stop string;
// earlier prefixes were checked last step.
std::int64_t locate_str_stop_finished_len(const StopCriteria& criteria,
                                          std::span<const std::uint32_t> output_ids,
                                          std::int64_t new_accepted_len,
                                          const std::string& stop_str,
                                          const TailDetokenizer& detokenize) {
  const auto output_len = static_cast<std::int64_t>(output_ids.size());
  const std::int64_t tail_len = stop_match_tail_len(criteria, output_len, new_accepted_len);
  const std::int64_t start = output_len - tail_len;
  for (std::int64_t token_count = std::max<std::int64_t>(1, tail_len - new_accepted_len + 1);
       token_count < tail_len; ++token_count) {
    if (detokenize(slice(output_ids, start, start + token_count)).find(stop_str) !=
        std::string::npos)
      return start + token_count;
  }
  // The full window is already known to match.
  return output_len;
}

// A stop located past the length budget becomes a length finish at the budget.
void cap_at_max_new_tokens(const StopCriteria& criteria, FinishDecision& decision) {
  if (decision.finished_len > criteria.max_new_tokens) {
    decision.reason = FinishMatch{FinishMatch::Kind::kLength, std::nullopt, {},
                                  criteria.max_new_tokens};
    decision.finished_len = criteria.max_new_tokens;
  }
}

}  // namespace

StopCriteria make_stop_criteria(const ResolvedSamplingParameters& sampling,
                                std::vector<std::int64_t> model_eos_token_ids,
                                std::int64_t max_new_tokens) {
  StopCriteria criteria;
  criteria.stop_token_ids = sampling.stop_token_ids;
  criteria.eos_token_ids = std::move(model_eos_token_ids);
  criteria.ignore_eos = sampling.ignore_eos;
  criteria.stop_strs = sampling.stop_strs;
  criteria.stop_str_max_len = sampling.stop_str_max_len;
  criteria.stop_regex_strs = sampling.stop_regex_strs;
  criteria.stop_regex_max_len = sampling.stop_regex_max_len;
  for (const auto& pattern : sampling.stop_regex_strs) criteria.stop_regex.emplace_back(pattern);
  criteria.max_new_tokens = max_new_tokens;
  criteria.min_new_tokens = sampling.min_new_tokens;
  return criteria;
}

std::int64_t stop_str_max_len(const std::vector<std::string>& stop_strs,
                              const std::function<std::size_t(const std::string&)>& token_count) {
  std::int64_t longest = 0;
  for (const std::string& stop : stop_strs)
    longest = std::max(longest, static_cast<std::int64_t>(token_count(stop)));
  return longest;
}

GenerationFinishReason generation_finish_reason(const FinishMatch& reason) {
  GenerationFinishReason result;
  switch (reason.kind) {
    case FinishMatch::Kind::kMatchedToken:
      result.kind = GenerationFinishReasonKind::Stop;
      if (reason.matched_token)
        result.matched_token_id = static_cast<std::uint32_t>(*reason.matched_token);
      break;
    case FinishMatch::Kind::kMatchedStr:
      result.kind = GenerationFinishReasonKind::Stop;
      result.matched_str = reason.matched_str;
      break;
    case FinishMatch::Kind::kLength:
      result.kind = GenerationFinishReasonKind::Length;
      break;
    case FinishMatch::Kind::kAbort:
      result.kind = GenerationFinishReasonKind::Abort;
      result.message = reason.matched_str;
      result.status_code = 400;
      result.err_type = "BadRequestError";
      break;
  }
  return result;
}

std::optional<FinishDecision>
update_finish_state(const StopCriteria& criteria, std::span<const std::uint32_t> output_ids,
                    std::int64_t new_accepted_len, bool grammar_terminated,
                    const TailDetokenizer& detokenize) {
  const auto output_len = static_cast<std::int64_t>(output_ids.size());
  if (new_accepted_len < 0 || new_accepted_len > output_len)
    throw std::invalid_argument("update_finish_state: invalid accepted length");
  const std::int64_t first_new = output_len - new_accepted_len;

  // An out-of-range id is replaced with the request's stop id (an EOS id when
  // it has one) before any decode.
  if (criteria.vocab_size) {
    for (std::int64_t offset = first_new; offset < output_len; ++offset) {
      if (static_cast<std::int64_t>(output_ids[offset]) < *criteria.vocab_size) continue;
      FinishDecision decision;
      decision.reason = FinishMatch{FinishMatch::Kind::kMatchedStr, std::nullopt,
                                    "NaN happened", 0};
      decision.finished_len = offset + 1;
      if (!criteria.stop_token_ids.empty())
        decision.replacement = {offset, criteria.stop_token_ids.front()};
      if (!criteria.eos_token_ids.empty())
        decision.replacement = {offset, criteria.eos_token_ids.front()};
      cap_at_max_new_tokens(criteria, decision);
      return decision;
    }
  }

  // Stop strings and regexes. A stop string beats a stop token matched in the
  // same step: trimming at the token would leak the stop string.
  if ((!criteria.stop_strs.empty() || !criteria.stop_regex.empty()) && new_accepted_len > 0) {
    if (!detokenize)
      throw std::logic_error("update_finish_state: stop strings need a detokenizer");
    const std::int64_t tail_len = stop_match_tail_len(criteria, output_len, new_accepted_len);
    const std::string tail = detokenize(slice(output_ids, output_len - tail_len, output_len));
    for (const std::string& stop_str : criteria.stop_strs) {
      if (tail.find(stop_str) == std::string::npos) continue;
      FinishDecision decision;
      decision.reason = FinishMatch{FinishMatch::Kind::kMatchedStr, std::nullopt, stop_str, 0};
      decision.finished_len = locate_str_stop_finished_len(criteria, output_ids,
                                                           new_accepted_len, stop_str,
                                                           detokenize);
      cap_at_max_new_tokens(criteria, decision);
      return decision;
    }
    for (std::size_t i = 0; i < criteria.stop_regex.size(); ++i) {
      const auto& regex = criteria.stop_regex[i];
      const bool full_window_matched = regex.search(tail).has_value();
      if (!full_window_matched && new_accepted_len <= 1) continue;
      FinishDecision decision;
      // FINISHED_MATCHED_REGEX serializes its original pattern as `matched`.
      decision.reason = FinishMatch{FinishMatch::Kind::kMatchedStr, std::nullopt,
                                    criteria.stop_regex_strs[i], 0};
      decision.finished_len = full_window_matched ? output_len : 0;
      const auto start = output_len - tail_len;
      for (auto count = std::max<std::int64_t>(1, tail_len - new_accepted_len + 1);
           count < tail_len; ++count) {
        if (regex.search(detokenize(slice(output_ids, start, start + count)))) {
          decision.finished_len = start + count;
          break;
        }
      }
      if (!decision.finished_len) continue;
      cap_at_max_new_tokens(criteria, decision);
      return decision;
    }
  }

  // Token-based finish. A stop token beats the length cap: a step can cross
  // max_new_tokens in the step its EOS lands.
  if (!criteria.ignore_eos) {
    for (std::int64_t offset = first_new; offset < output_len; ++offset) {
      const auto token = static_cast<std::int64_t>(output_ids[offset]);
      if (offset + 1 < static_cast<std::int64_t>(criteria.min_new_tokens)) continue;
      if (!contains(criteria.stop_token_ids, token) && !contains(criteria.eos_token_ids, token))
        continue;
      FinishDecision decision;
      decision.reason = FinishMatch{FinishMatch::Kind::kMatchedToken, token, {}, 0};
      decision.finished_len = offset + 1;
      cap_at_max_new_tokens(criteria, decision);
      return decision;
    }
  }

  if (output_len >= criteria.max_new_tokens) {
    FinishDecision decision;
    decision.reason = FinishMatch{FinishMatch::Kind::kLength, std::nullopt, {},
                                  criteria.max_new_tokens};
    decision.finished_len = criteria.max_new_tokens;
    return decision;
  }

  if (grammar_terminated && output_len > 0) {
    FinishDecision decision;
    decision.reason = FinishMatch{FinishMatch::Kind::kMatchedToken,
                                  static_cast<std::int64_t>(output_ids.back()), {}, 0};
    decision.finished_len = output_len;
    return decision;
  }
  return std::nullopt;
}

}  // namespace qvac_grid
