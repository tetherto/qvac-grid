#include "qvac_grid/mem_cache/request_to_token_pool.h"

#include <ATen/Parallel.h>
#include <iostream>
#include <memory>
#include <vector>

int main() {
  at::set_num_threads(1);
  std::unique_ptr<qvac_grid::RequestToTokenPool> pool;
  char op;
  while (std::cin >> op) {
    std::vector<qvac_grid::RequestSlotAllocation> selected;
    bool failed = false;
    if (op == 'N') {
      std::int64_t size;
      std::cin >> size;
      pool = std::make_unique<qvac_grid::RequestToTokenPool>(size, 8, at::kCPU);
    } else if (op == 'A') {
      std::size_t count;
      std::cin >> count;
      auto result = pool->allocate_rows(count);
      failed = !result;
      if (result) selected = *result;
    } else if (op == 'F') {
      std::size_t count;
      std::cin >> count;
      for (std::size_t i = 0; i < count; ++i) {
        std::int64_t slot;
        std::cin >> slot;
        selected.push_back({slot, pool->generations().at(slot)});
      }
      pool->release_rows(selected);
      selected.clear();
    } else if (op == 'C') {
      pool->clear();
    } else {
      return 2;
    }
    std::cout << "{\"allocated\":";
    if (failed) std::cout << "null";
    else {
      std::cout << '[';
      for (std::size_t i = 0; i < selected.size(); ++i)
        std::cout << (i ? "," : "") << selected[i].slot;
      std::cout << ']';
    }
    std::cout << ",\"available\":" << pool->available_size() << ",\"generations\":[";
    const auto& generations = pool->generations();
    for (std::size_t i = 0; i < generations.size(); ++i)
      std::cout << (i ? "," : "") << generations[i];
    std::cout << "]}\n";
  }
}
