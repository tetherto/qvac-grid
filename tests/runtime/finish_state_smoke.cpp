// update_finish_state on hand-written requests: the precedence (stop string,
// stop token, length, grammar), finished_len for speculative chains, the
// length cap, and the native min_new_tokens gate.
// finish_state_differential compares random requests with SGLang.

#include "qvac_grid/managers/finish_state.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using qvac_grid::FinishMatch;
using qvac_grid::StopCriteria;
using qvac_grid::update_finish_state;

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("check failed: " + what);
}

// Token t decodes to kTable[t].
const std::vector<std::string> kTable = {"a", "b", "</", "s>", "x", "<eos>"};
std::string decode(const std::vector<std::uint32_t>& ids) {
  std::string text;
  for (const std::uint32_t id : ids) text += kTable.at(id);
  return text;
}

StopCriteria criteria(std::int64_t max_new) {
  StopCriteria result;
  result.eos_token_ids = {5};
  result.max_new_tokens = max_new;
  return result;
}

}  // namespace

int main() {
  try {
    // A stop token finishes the request and keeps it (trimming is the
    // detokenizer's); ignore_eos disables it.
    {
      const std::vector<std::uint32_t> output = {0, 5};
      const auto stop = update_finish_state(criteria(8), output, 1, false);
      expect(stop && stop->reason.kind == FinishMatch::Kind::kMatchedToken &&
                 stop->reason.matched_token == 5 && stop->finished_len == 2,
             "EOS finishes");
      auto ignore = criteria(8);
      ignore.ignore_eos = true;
      expect(!update_finish_state(ignore, output, 1, false), "ignore_eos keeps going");
    }
    // A speculative chain that accepts tokens past the stop keeps the prefix
    // through the stop.
    {
      const std::vector<std::uint32_t> output = {0, 1, 5, 0, 1};
      const auto stop = update_finish_state(criteria(8), output, 4, false);
      expect(stop && stop->finished_len == 3, "speculative chain trims after the stop");
    }
    // A stop token beats the length budget it lands on; a step that crosses
    // the budget before its stop is a length finish at the budget.
    {
      const std::vector<std::uint32_t> at_budget = {0, 1, 5};
      const auto stop = update_finish_state(criteria(3), at_budget, 1, false);
      expect(stop && stop->reason.kind == FinishMatch::Kind::kMatchedToken,
             "stop token at the budget");
      const std::vector<std::uint32_t> past_budget = {0, 1, 0, 5};
      const auto capped = update_finish_state(criteria(3), past_budget, 3, false);
      expect(capped && capped->reason.kind == FinishMatch::Kind::kLength &&
                 capped->reason.length == 3 && capped->finished_len == 3,
             "stop past the budget becomes a length finish");
    }
    // Grammar termination is checked after the length budget.
    {
      const std::vector<std::uint32_t> output = {0, 1};
      const auto length = update_finish_state(criteria(2), output, 1, true);
      expect(length && length->reason.kind == FinishMatch::Kind::kLength,
             "length before grammar termination");
      const auto grammar = update_finish_state(criteria(8), output, 1, true);
      expect(grammar && grammar->reason.kind == FinishMatch::Kind::kMatchedToken &&
                 grammar->reason.matched_token == 1 && grammar->finished_len == 2,
             "grammar termination matches the last token");
    }
    // A stop string spanning tokens finishes at the token completing it and
    // beats a stop token in the same step.
    {
      auto stops = criteria(8);
      stops.stop_strs = {"</s>"};
      stops.stop_str_max_len = 2;
      const std::vector<std::uint32_t> output = {0, 2, 3, 5};
      const auto stop = update_finish_state(stops, output, 3, false, decode);
      expect(stop && stop->reason.kind == FinishMatch::Kind::kMatchedStr &&
                 stop->reason.matched_str == "</s>" && stop->finished_len == 3,
             "stop string located inside the chain");
      const std::vector<std::uint32_t> partial = {0, 2};
      expect(!update_finish_state(stops, partial, 1, false, decode),
             "a stop-string prefix keeps going");
    }
    // An out-of-range id finishes with an EOS id in its place.
    {
      auto bounded = criteria(8);
      bounded.vocab_size = 6;
      bounded.stop_token_ids = {4};
      const std::vector<std::uint32_t> output = {0, 9};
      const auto nan = update_finish_state(bounded, output, 1, false);
      expect(nan && nan->reason.kind == FinishMatch::Kind::kMatchedStr &&
                 nan->reason.matched_str == "NaN happened" && nan->finished_len == 2 &&
                 nan->replacement && nan->replacement->offset == 1 &&
                 nan->replacement->token == 5,
             "out-of-range id");
    }
    // Native deviation: a stop token before min_new_tokens does not finish.
    {
      auto gated = criteria(8);
      gated.min_new_tokens = 3;
      const std::vector<std::uint32_t> early = {0, 5};
      expect(!update_finish_state(gated, early, 1, false), "stop token before min_new_tokens");
      const std::vector<std::uint32_t> late = {0, 5, 5};
      const auto stop = update_finish_state(gated, late, 2, false);
      expect(stop && stop->finished_len == 3, "first stop token at min_new_tokens");
    }
    // make_stop_criteria takes the request's stop ids and the model's EOS.
    {
      qvac_grid::ResolvedSamplingParameters sampling;
      sampling.stop_token_ids = {4};
      sampling.min_new_tokens = 1;
      const auto made = qvac_grid::make_stop_criteria(sampling, {5}, 7);
      expect(made.stop_token_ids == std::vector<std::int64_t>({4}) &&
                 made.eos_token_ids == std::vector<std::int64_t>({5}) &&
                 made.max_new_tokens == 7 && made.min_new_tokens == 1 && !made.ignore_eos,
             "make_stop_criteria");
    }
    std::cout << "component=finish_state\nstatus=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
