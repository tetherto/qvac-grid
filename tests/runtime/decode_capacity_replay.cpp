#include "qvac_grid/scheduler/scheduler.h"

#include <iostream>

int main() {
  std::int64_t page, reserve, committed, allocated;
  while (std::cin >> page >> reserve >> committed >> allocated)
    std::cout << qvac_grid::decode_kv_tokens_required(committed, allocated, page, reserve)
              << '\n';
  return std::cin.eof() ? 0 : 1;
}
