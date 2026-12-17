#include "qvac_grid/layers/moe/checkpoint_weights.h"
#include <iostream>
using namespace qvac_grid;
int main() {
  try {
    // EP-local experts and pre-sharded checkpoint experts retain whole blocks.
    validate_block_fp8_expert_layout({640, 4096}, {4096, 640}, 4096, 640, 128);
    validate_block_fp8_expert_layout({128, 256}, {256, 128}, 256, 128, 128);
    for (const auto shard : {64, 320, 512}) {
      bool rejected = false;
      try { validate_block_fp8_expert_layout({640,4096}, {4096,640}, 4096, shard, 128); }
      catch (const std::invalid_argument& e) {
        rejected = std::string(e.what()).find("TP-sharded experts") != std::string::npos;
      }
      if (!rejected) throw std::runtime_error("TP partition accepted by whole-expert runner");
    }
    bool rejected = false;
    try { validate_block_fp8_expert_layout({96,256}, {256,96}, 256, 96, 128); }
    catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected) throw std::runtime_error("partial scale block accepted");
    std::cout << "PASS whole-expert FP8 layouts and explicit TP/refinement rejection\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
