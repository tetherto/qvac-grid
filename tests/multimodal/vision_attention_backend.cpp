// Vision attention backend selection and FA4's SM10x q_stage choice.
#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include "qvac_grid/layers/attention/vision_flash4_attention.h"

#include <iostream>

using namespace qvac_grid;
namespace {
void require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
template<class F> void rejects(F f, const std::string& what) {
  try { f(); } catch (const std::invalid_argument&) { return; }
  throw std::runtime_error("missing refusal: " + what);
}
}  // namespace
int main() {
  try {
    const auto pick = determine_vision_attention_backend;
    // Platform defaults: Hopper fa3, SM10x fa4, other CUDA triton_attn.
    require(pick("", "", 9) == "fa3", "SM90 default");
    require(pick("", "", 10) == "fa4", "SM10x default");
    require(pick("auto", "", 10) == "fa4", "auto is unset");
    for (int major : {8, 11, 12}) require(pick("", "", major) == "triton_attn", "other CUDA default");
    // Priority: --mm-attention-backend, then the model's qkv_backend.
    require(pick("fa4", "sdpa", 9) == "fa4", "server override wins");
    require(pick("", "sdpa", 10) == "sdpa", "model backend before platform default");
    require(pick("fa3", "", 9) == "fa3", "explicit fa3 on Hopper");
    for (int major : {10, 11, 12}) {
      rejects([&] { (void)pick("fa3", "", major); }, "fa3 on Blackwell override");
      rejects([&] { (void)pick("", "fa3", major); }, "fa3 on Blackwell model backend");
    }
    rejects([&] { (void)pick("fa5", "", 9); }, "unknown override");
    rejects([&] { (void)pick("", "flash", 9); }, "unknown model backend");
    // q_stage 2 once the packed query rows exceed FA4's 128-row tile.
    require(VisionFlash4Attention::q_stage(128, 1) == 1 && VisionFlash4Attention::q_stage(129, 1) == 2,
            "MHA q_stage boundary");
    require(VisionFlash4Attention::q_stage(42, 3) == 1 && VisionFlash4Attention::q_stage(43, 3) == 2,
            "GQA packed q_stage boundary");
    std::cout << "PASS vision attention backend selection\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
