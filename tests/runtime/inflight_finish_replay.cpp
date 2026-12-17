#include "qvac_grid/scheduler/scheduler.h"

#include <iostream>
#include <memory>
#include <string>

int main() {
  std::size_t count;
  while (std::cin >> count) {
    if (count > 32) return 1;
    qvac_grid::ScheduleBatch batch, queued;
    for (std::size_t row = 0; row < count; ++row) {
      std::int64_t maximum, generated;
      int membership;
      if (!(std::cin >> maximum >> generated >> membership) || generated < 0 ||
          generated > 8192 || membership < 0 || membership > 2) return 1;
      auto req = std::make_shared<qvac_grid::Req>(std::to_string(row),
          std::vector<qvac_grid::SchedulerTokenId>{1}, maximum);
      req->output_ids.resize(static_cast<std::size_t>(generated));
      batch.reqs.push_back(req);
      if (membership == 1) queued.reqs.push_back(req);
      // Same public rid, different lifetime: it must not count as queued.
      if (membership == 2) queued.reqs.push_back(std::make_shared<qvac_grid::Req>(*req));
    }
    const auto finishing = qvac_grid::reqs_finishing_inflight(batch, queued);
    std::uint64_t mask = 0;
    for (const auto &req : finishing) mask |= std::uint64_t{1} << std::stoul(req->rid);
    std::cout << mask << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
