#include "qvac_grid/sampling/stop_regex.h"
#include "qvac_grid/utils/json.h"
#include "qvac_grid/managers/finish_state.h"
#include <iostream>

int main() {
  using namespace qvac_grid;
  std::string line;
  while (std::getline(std::cin, line)) {
    try {
      const auto input = json::parse(line);
      const auto& pattern = input.at("pattern").string();
      if (input.object().contains("steps")) {
        ResolvedSamplingParameters sampling;
        sampling.stop_regex_strs = {pattern};
        sampling.stop_regex_max_len = stop_regex_max_len(sampling.stop_regex_strs);
        auto criteria = make_stop_criteria(sampling, {}, 1000000);
        const auto& pieces = input.at("pieces").array();
        const TailDetokenizer decode = [&](const std::vector<std::uint32_t>& ids) {
          std::string text;
          for (auto id : ids) text += pieces.at(id).string();
          return text;
        };
        std::vector<std::uint32_t> ids;
        std::cout << "[";
        bool first = true;
        for (const auto& step : input.at("steps").array()) {
          for (std::int64_t j = 0; j < step.integer(); ++j) ids.push_back(ids.size());
          auto decision = update_finish_state(criteria, ids, step.integer(), false, decode);
          if (!first) std::cout << ',';
          first = false;
          if (decision) { std::cout << decision->finished_len; break; }
          std::cout << "null";
        }
        std::cout << "]\n";
        continue;
      }
      StopRegex regex(pattern);
      std::string text;
      if (input.object().contains("text_bytes"))
        for (const auto& byte : input.at("text_bytes").array()) text += static_cast<char>(byte.integer());
      else text = input.at("text").string();
      const auto match = regex.search(text);
      std::cout << "{\"length\":" << regex.max_length() << ",\"match\":";
      if (match) std::cout << '[' << match->position << ',' << match->length << ']';
      else std::cout << "null";
      std::cout << "}\n";
    } catch (const std::exception&) { std::cout << "{\"error\":true}\n"; }
  }
}
