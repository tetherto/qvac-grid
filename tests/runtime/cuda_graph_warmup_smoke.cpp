#include "qvac_grid/model_executor/cuda_graph_warmup.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
}

int main() {
  try {
    const std::vector<std::string> expected{
        "sync", "barrier", "forward", "sync", "cleanup",
        "sync", "barrier", "forward", "sync", "cleanup"};
    // Fail at each boundary, including each cleanup. No later forward or
    // cleanup may run after a failure, and a fresh attempt must work.
    for (int failure = -1; failure < static_cast<int>(expected.size()); ++failure) {
      std::vector<std::string> events;
      auto record = [&](const char* event) {
        events.emplace_back(event);
        if (static_cast<int>(events.size()) - 1 == failure)
          throw std::runtime_error("injected failure");
      };
      bool failed = false;
      try {
        qvac_grid::run_cuda_graph_warmup(
            [&] { record("sync"); }, [&] { record("barrier"); },
            [&] { record("forward"); },
            [&] { record("cleanup"); });
      } catch (const std::runtime_error& error) {
        require(std::string(error.what()) == "injected failure", "unexpected error");
        failed = true;
      }
      require(failed == (failure >= 0), "failure was swallowed");
      const auto end = failure < 0 ? expected.end() : expected.begin() + failure + 1;
      require(events == std::vector<std::string>(expected.begin(), end),
              "warmup ordering or failure boundary changed");
      events.clear();
      qvac_grid::run_cuda_graph_warmup(
          [&] { events.emplace_back("sync"); },
          [&] { events.emplace_back("barrier"); },
          [&] { events.emplace_back("forward"); },
          [&] { events.emplace_back("cleanup"); });
      require(events == expected, "fresh warmup failed after an earlier exception");
    }
    std::cout << "two_warmups_cleanup_failure_recovery=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
