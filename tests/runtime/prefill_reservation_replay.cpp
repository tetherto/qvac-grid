#include "qvac_grid/scheduler/scheduler.h"

#include <iomanip>
#include <iostream>
#include <memory>

int main() {
  double ratio;
  bool ignore_eos;
  std::int64_t maximum, generated;
  std::cout << std::setprecision(17);
  while (std::cin >> ratio >> ignore_eos >> maximum >> generated) {
    if (generated < 0 || generated > maximum) return 1;
    qvac_grid::PrefillConfig config;
    config.new_token_ratio = ratio;
    qvac_grid::ScheduleBatch running;
    auto req = std::make_shared<qvac_grid::Req>("running",
        std::vector<qvac_grid::SchedulerTokenId>{1}, maximum);
    req->output_ids.resize(static_cast<std::size_t>(generated));
    req->ignore_eos = ignore_eos;
    running.reqs.push_back(req);
    const qvac_grid::PrefillAdder adder(config, {}, running);
    std::cout << -adder.rem_total_tokens_exact() << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
