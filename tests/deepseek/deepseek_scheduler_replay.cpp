#include "qvac_grid/managers/scheduler_loop.h"

#include <iostream>

int main() {
  using namespace qvac_grid;
  std::string policy;
  bool low;
  std::size_t count;
  while (std::cin >> policy >> low >> count) {
    ScheduleArguments schedule;
    schedule.retraction_policy = policy;
    schedule.enable_priority_scheduling = true;
    schedule.schedule_low_priority_values_first = low;
    // DeepSeek's paged FULL + SWA configuration; no device allocation.
    const auto config = make_scheduler_config(256, 16384, 16, 8192,
                                              schedule, 128, 8192);
    std::vector<ReqPtr> reqs;
    for (std::size_t i = 0; i < count; ++i) {
      std::size_t prompt, output;
      bool has_priority;
      std::int64_t priority;
      std::cin >> prompt >> output >> has_priority >> priority;
      auto req = std::make_shared<Req>(std::to_string(i),
          std::vector<SchedulerTokenId>(prompt, 1), 64);
      req->output_ids.resize(output, 1);
      if (has_priority) req->priority = priority;
      reqs.push_back(std::move(req));
    }
    for (auto index : decode_retraction_order(reqs, config))
      std::cout << index << ' ';
    std::cout << '\n';
  }
  return std::cin.eof() ? 0 : 1;
}
