#include "qvac_grid/distributed/parallel_config.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void require_rejected(const std::function<void()> &operation,
                      const std::string &needle) {
  try {
    operation();
  } catch (const std::invalid_argument &error) {
    require(std::string(error.what()).find(needle) != std::string::npos,
            "topology rejection diagnostic changed");
    return;
  }
  throw std::runtime_error("invalid topology was accepted");
}

} // namespace

int main() {
  try {
    for (const int world_size : {1, 2, 4, 8}) {
      std::vector<int> devices;
      for (int rank = 0; rank < world_size; ++rank)
        devices.push_back(rank);
      const auto config = qvac_grid::ParallelConfig::local_tensor_parallel(devices);
      require(config.tp_size == world_size, "TP world size was not preserved");
      config.validate_coordinator();
      auto expert = config;
      expert.ep_size = world_size;
      expert.validate_coordinator();
      require(expert.local_devices.size() == static_cast<std::size_t>(world_size),
              "EP must not multiply the TP process world");
    }

    const auto pseudo =
        qvac_grid::ParallelConfig::local_tensor_parallel({3, 3}, true);
    require(pseudo.same_device_tp2_compatibility,
            "same-device TP2 compatibility mode was not retained");

    require_rejected(
        [] { (void)qvac_grid::ParallelConfig::local_tensor_parallel({0, 0}); },
        "distinct");
    require_rejected(
        [] { (void)qvac_grid::ParallelConfig::local_tensor_parallel({0, 1, 2}, true); },
        "exactly two");
    require_rejected(
        [] { (void)qvac_grid::ParallelConfig::local_tensor_parallel({}); },
        "positive");

    qvac_grid::ParallelConfig unsupported =
        qvac_grid::ParallelConfig::local_tensor_parallel({0, 1, 2, 3});
    // Hybrid MoE EP x TP is a valid topology; adapters decide which layouts
    // they serve. EP must divide TP.
    unsupported.ep_size = 2;
    unsupported.validate_coordinator();
    unsupported.ep_size = 3;
    require_rejected([&] { unsupported.validate_coordinator(); },
                     "divisible by MoE EP");
    unsupported.ep_size = 1;
    unsupported.dp_size = 2;
    require_rejected([&] { unsupported.validate_coordinator(); },
                     "DP=PP=CP=1");
    unsupported.dp_size = 1;
    unsupported.pp_size = 2;
    require_rejected([&] { unsupported.validate_coordinator(); },
                     "DP=PP=CP=1");
    unsupported.pp_size = 1;
    unsupported.cp_size = 2;
    require_rejected([&] { unsupported.validate_coordinator(); },
                     "DP=PP=CP=1");

    qvac_grid::ParallelConfig worker;
    worker.tp_size = 4;
    worker.tp_rank = 3;
    worker.local_devices = {3};
    worker.validate_worker();
    worker.ep_size = 4;
    worker.ep_rank = 3;
    worker.validate_worker();
    worker.ep_rank = 0;
    require_rejected([&] { worker.validate_worker(); }, "matching EP and TP ranks");
    // EP 2 inside TP 4: moe_tp_size 2, TP rank 3 is MoE EP rank 1.
    worker.ep_size = 2;
    worker.ep_rank = 1;
    worker.validate_worker();
    worker.ep_rank = 0;
    require_rejected([&] { worker.validate_worker(); }, "matching EP and TP ranks");
    worker.ep_size = 4;
    worker.ep_rank = 3;
    worker.tp_rank = 4;
    require_rejected([&] { worker.validate_worker(); }, "TP rank");

    std::cout << "parallel_config_smoke: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "parallel_config_smoke: FAIL: " << error.what() << '\n';
    return 1;
  }
}
