#include "qvac_grid/distributed/symm_workspace.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using namespace qvac_grid;
int main() {
  try {
    const auto check = [](bool ok) { if (!ok) throw std::runtime_error("workspace capacity mismatch"); };
    auto cap = workspace_capacity({{"all_reduce", 1025, 0, 7}, {"vocab", 1024, 8193, 1}}, 132);
    check(cap.push_slot_bytes == 2048 && cap.pull_bytes == 9216 && cap.semaphores == 132);
    check(cap.fits({"late", 2048, 9216, 132}));
    check(!cap.fits({"large_push", 2049, 0, 0}));
    check(!cap.fits({"large_pull", 0, 9217, 0}));
    check(!cap.fits({"wide_launch", 0, 0, 133}));
    cap = workspace_capacity({{"semaphore_only", 0, 0, 256}}, 16);
    check(cap.push_slot_bytes == 1024 && cap.pull_bytes == 0 && cap.semaphores == 256);
    for (const auto& request : std::vector<WorkspaceRequest>{
             {"negative", -1, 0, 0}, {"negative", 0, -1, 0},
             {"negative", 0, 0, -1}, {"", 1, 1, 1}}) {
      bool rejected = false;
      try { (void)workspace_capacity({request}, 1); }
      catch (const std::invalid_argument&) { rejected = true; }
      check(rejected);
    }
    bool overflow = false;
    try { (void)workspace_capacity({{"overflow", std::numeric_limits<std::int64_t>::max(), 0, 0}}, 1); }
    catch (const std::overflow_error&) { overflow = true; }
    check(overflow);
    std::cout << "workspace capacity: passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
