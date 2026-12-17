// Replays tools/upstream_reference/finish_state_differential.py's requests
// through qvac_grid::update_finish_state and prints the harness's trace
// format; finish_state_differential.py compares it with upstream's.
//
//   qvac_grid_finish_state_replay cases_<seed>.txt

#include "qvac_grid/managers/finish_state.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split(const std::string& text, char separator) {
  std::vector<std::string> parts;
  if (text == "-") return parts;
  std::string part;
  std::istringstream stream(text);
  while (std::getline(stream, part, separator)) parts.push_back(part);
  return parts;
}

std::vector<std::int64_t> integers(const std::string& text) {
  std::vector<std::int64_t> values;
  for (const auto& part : split(text, ',')) values.push_back(std::stoll(part));
  return values;
}

std::string join(const std::vector<std::uint32_t>& ids) {
  std::string text;
  for (std::size_t i = 0; i < ids.size(); ++i)
    text += (i ? "," : "") + std::to_string(ids[i]);
  return text;
}

std::string reason_text(const qvac_grid::FinishMatch& reason) {
  using Kind = qvac_grid::FinishMatch::Kind;
  switch (reason.kind) {
    case Kind::kMatchedToken: return "matched_token " + std::to_string(*reason.matched_token);
    case Kind::kMatchedStr: return "matched_str " + reason.matched_str;
    case Kind::kLength: return "length " + std::to_string(reason.length);
  }
  throw std::logic_error("unknown finish kind");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: qvac_grid_finish_state_replay CASES");
    std::ifstream input(argv[1]);
    if (!input) throw std::runtime_error(std::string("cannot read ") + argv[1]);
    std::string line;
    std::getline(input, line);
    std::istringstream header(line);
    std::string word;
    std::int64_t vocab = 0;
    header >> word >> vocab;
    if (word != "table") throw std::runtime_error("cases file must start with the table");
    std::vector<std::string> strings;
    while (header >> word) strings.push_back(word);
    const qvac_grid::TailDetokenizer detokenize = [&](const std::vector<std::uint32_t>& ids) {
      std::string text;
      for (const std::uint32_t id : ids) text += strings.at(id);
      return text;
    };

    for (std::size_t index = 0; std::getline(input, line); ++index) {
      std::istringstream fields(line);
      fields >> word;  // "case"
      std::map<std::string, std::string> values;
      while (fields >> word) {
        const auto equals = word.find('=');
        values[word.substr(0, equals)] = word.substr(equals + 1);
      }
      qvac_grid::StopCriteria criteria;
      criteria.stop_token_ids = integers(values.at("stop_ids"));
      criteria.eos_token_ids = integers(values.at("eos_ids"));
      criteria.ignore_eos = values.at("ignore_eos") == "1";
      criteria.stop_strs = split(values.at("stop_strs"), '|');
      for (const auto& stop : criteria.stop_strs)
        criteria.stop_str_max_len =
            std::max(criteria.stop_str_max_len, static_cast<std::int64_t>(stop.size()));
      criteria.max_new_tokens = std::stoll(values.at("max_new"));
      criteria.vocab_size = vocab;
      const std::int64_t grammar_at = std::stoll(values.at("grammar_at"));
      const auto chain = integers(values.at("chain"));
      const auto steps = integers(values.at("steps"));

      std::vector<std::uint32_t> output;
      std::size_t consumed = 0;
      for (std::size_t step = 0; step < steps.size(); ++step) {
        const auto n = static_cast<std::size_t>(steps[step]);
        for (std::size_t i = 0; i < n; ++i)
          output.push_back(static_cast<std::uint32_t>(chain.at(consumed + i)));
        consumed += n;
        const bool grammar_terminated =
            grammar_at > 0 && static_cast<std::int64_t>(output.size()) >= grammar_at;
        const auto decision = qvac_grid::update_finish_state(
            criteria, output, static_cast<std::int64_t>(n), grammar_terminated, detokenize);
        if (!decision) {
          std::cout << "case=" << index << " step=" << step << " running\n";
          continue;
        }
        if (decision->replacement)
          output.at(static_cast<std::size_t>(decision->replacement->offset)) =
              static_cast<std::uint32_t>(decision->replacement->token);
        std::cout << "case=" << index << " step=" << step << ' '
                  << reason_text(decision->reason) << " finished_len=" << decision->finished_len
                  << " output=" << join(output) << '\n';
        break;
      }
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
