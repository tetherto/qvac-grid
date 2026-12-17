#include "qvac_grid/speculative/dflash_draft_ring.h"
#include "qvac_grid/speculative/dflash_utils.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

int main() {
  std::string op;
  std::int64_t a, b, c;
  while (std::cin >> op >> a >> b >> c) {
    try {
      if (op == "layers") {
        const auto layers = qvac_grid::build_target_layer_ids(a, b);
        std::cout << '[';
        for (std::size_t i = 0; i < layers.size(); ++i)
          std::cout << (i ? "," : "") << layers[i];
        std::cout << "]\n";
      } else if (op == "rows") {
        std::cout << qvac_grid::draft_kv_ring_rows_per_req(a, b, c) << '\n';
      } else if (op == "pool") {
        std::cout << qvac_grid::draft_kv_ring_pool_rows(a, b, c) << '\n';
      } else {
        throw std::invalid_argument("unknown operation");
      }
    } catch (const std::exception& error) {
      std::cout << "error: " << error.what() << '\n';
    }
  }
  return std::cin.eof() ? 0 : 1;
}
