// layer_norm_gated_fwd's rows-per-program choice.
#include "qvac_grid/layers/norm/fused_norm_gate.h"

#include <iostream>
#include <utility>
#include <stdexcept>
#include <string>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
}  // namespace
int main() {
  try {
    const auto bt = layer_norm_gated_block_rows;
    const auto bf16 = at::kBFloat16;
    // SM 10.3, PDL, BF16 D=128, RMSNorm with sigmoid gate: 8 for 8..256 rows.
    for (std::int64_t rows : {8, 32, 64, 128, 256})
      require(bt(rows, 128, bf16, true, true, 10, 3) == 8, "sm103 sigmoid rows " + std::to_string(rows));
    for (std::int64_t rows : {1, 7, 257, 4096})
      require(bt(rows, 128, bf16, true, true, 10, 3) == 32, "sm103 sigmoid outside 8..256");
    // Other modes keep the rows == 64 condition.
    require(bt(64, 128, bf16, false, true, 10, 3) == 8, "other mode rows 64");
    require(bt(128, 128, bf16, false, true, 10, 3) == 32, "other mode rows 128");
    // Every other architecture, width, dtype or PDL setting uses 32.
    for (auto cc : {std::pair{9, 0}, std::pair{10, 0}, std::pair{12, 0}})
      require(bt(64, 128, bf16, true, true, cc.first, cc.second) == 32, "non-sm103");
    require(bt(64, 64, bf16, true, true, 10, 3) == 32, "D != 128");
    require(bt(64, 128, at::kHalf, true, true, 10, 3) == 32, "FP16");
    require(bt(64, 128, bf16, true, false, 10, 3) == 32, "no PDL");
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
