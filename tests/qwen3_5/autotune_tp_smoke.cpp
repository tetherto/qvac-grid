#include <iostream>
#include <stdexcept>

#include "qvac_grid/kernels/autotune_table.h"

int main() {
  try {
    qvac_grid::AutotuneTable table(qvac_grid::json::parse(R"({"triton":[
      {"kernel":"kkt","key":[48,16,128,16,"torch.bfloat16"],"config":{"BK":32}},
      {"kernel":"kkt","key":[24,8,128,16,"torch.bfloat16"],"config":{"BK":64}}
    ]})"));
    if (table.triton_config("kkt", "BK", {48, 16, 128, 16}) != 32 ||
        table.triton_config("kkt", "BK", {24, 8, 128, 16}) != 64)
      throw std::runtime_error("rank-local tuning choice overwritten");
    for (const auto& key : {std::vector<std::int64_t>{},
                            std::vector<std::int64_t>{12, 4, 128, 16}}) {
      bool rejected = false;
      try {
        (void)table.triton_config("kkt", "BK", key);
      } catch (const std::runtime_error&) {
        rejected = true;
      }
      if (!rejected)
        throw std::runtime_error("ambiguous/missing tuning accepted");
    }
    qvac_grid::AutotuneTable legacy(qvac_grid::json::parse(R"({"triton":[
      {"kernel":"kkt","key":[24,8,128,16,"torch.bfloat16"],"config":{"BK":64}}
    ]})"));
    if (legacy.triton_config("kkt", "BK") != 64 ||
        legacy.triton_config("kkt", "BK", {24, 8, 128, 16}) != 64)
      throw std::runtime_error("single-layout package compatibility changed");
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
