// CPU checks for the shared FlashInfer TRT-LLM BF16 MoE path and the draft
// (speculative) MoE runner resolution:
// - resolve_speculative_moe_runner_backend keeps an explicit draft runner and
//   otherwise derives it from the target's runner;
// - UnquantizedFusedMoEMethod selects use_flashinfer_trtllm_moe from the
//   layer's runner and rejects the unsupported routed variant;
// - trtllm_shuffle_row_indices / trtllm_bf16_block_layout reproduce
//   FlashInfer's row maps and the BF16 byte block layout, computed here
//   independently of FlashInfer's tables.
#include "qvac_grid/kernels/kernel_backend_defaults.h"
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/layers/moe/trtllm_moe_common.h"
#include "qvac_grid/layers/moe/unquantized.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac_grid;
namespace {
void check(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error(what);
}
// FlashInfer's row map, computed independently: the 32-row block shuffle
// (permute1) and, for gated activations, the gate/up row interleave
// (permute0), chained as permute0[permute1].
std::vector<std::int64_t> reference_rows(std::int64_t m, bool gated) {
  static const int map[32] = {0, 8, 16, 24, 1, 9, 17, 25, 2, 10, 18, 26, 3, 11, 19, 27,
                              4, 12, 20, 28, 5, 13, 21, 29, 6, 14, 22, 30, 7, 15, 23, 31};
  std::vector<std::int64_t> permute1(m), permute0(m), out(m);
  for (std::int64_t old = 0; old < m; ++old) permute1[(old / 32) * 32 + map[old % 32]] = old;
  for (std::int64_t i = 0; i < m; ++i) {
    if (!gated) { permute0[i] = i; continue; }
    const auto top = (m + 1) / 2;
    permute0[i] = i % 2 ? top + i / 2 : i / 2;
  }
  for (std::int64_t i = 0; i < m; ++i) out[i] = permute0[permute1[i]];
  return out;
}
}  // namespace

int main() {
  try {
    // Draft runner defaults.
    check(resolve_speculative_moe_runner_backend("", "flashinfer_trtllm") == "flashinfer_trtllm",
          "draft inherits the TRT-LLM target runner");
    check(resolve_speculative_moe_runner_backend("", "marlin") == "marlin", "draft inherits Marlin");
    check(resolve_speculative_moe_runner_backend("", "flashinfer_megamoe") == "flashinfer_trtllm",
          "megamoe target defaults the draft to flashinfer_trtllm");
    check(resolve_speculative_moe_runner_backend("", "lora_triton") == "auto", "lora target -> auto");
    check(resolve_speculative_moe_runner_backend("", "") == "auto", "unset target -> auto");
    check(resolve_speculative_moe_runner_backend("triton", "flashinfer_trtllm") == "triton",
          "explicit flag wins");
    check(resolve_speculative_moe_runner_backend("auto", "flashinfer_trtllm") == "auto",
          "explicit auto is kept, as upstream resolves the given value");
    // Shared-expert fusion is the target runner's process-wide choice.
    check(moe_runner_disables_shared_expert_fusion("flashinfer_trtllm") &&
          !moe_runner_disables_shared_expert_fusion("marlin"), "fusion policy");

    // Unquantized runner selection.
    check(UnquantizedFusedMoEMethod::uses_flashinfer_trtllm("flashinfer_trtllm"), "trtllm selects BF16 TRT-LLM");
    for (const auto* other : {"", "auto", "marlin", "triton"})
      check(!UnquantizedFusedMoEMethod::uses_flashinfer_trtllm(other),
            std::string("Triton runner for ") + other);
    bool rejected = false;
    try { (void)UnquantizedFusedMoEMethod::uses_flashinfer_trtllm("flashinfer_trtllm_routed"); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "unported routed BF16 runner must be rejected");

    // Row maps.
    for (const auto rows : {32, 64, 256, 2048})
      for (const bool gated : {false, true}) {
        const auto got = trtllm_shuffle_row_indices(rows, gated, at::kCPU);
        const auto want = reference_rows(rows, gated);
        check(got.numel() == rows, "row map size");
        for (std::int64_t i = 0; i < rows; ++i)
          check(got[i].item<std::int64_t>() == want[i],
                "row map rows=" + std::to_string(rows) + " gated=" + std::to_string(gated) +
                " index " + std::to_string(i));
      }
    rejected = false;
    try { (void)trtllm_shuffle_row_indices(48, false, at::kCPU); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "rows must be a multiple of 32");

    // Block layout: [E, M, K] BF16 -> [E, 2K/128, M, 64], bytes laid out as
    // convert_to_block_layout(tile.view(uint8)[perm], 128).
    for (const bool gated : {false, true}) {
      const std::int64_t e = 3, m = 64, k = 192;
      auto weight = at::randn({e, m, k}).to(at::kBFloat16);
      const auto original = weight.clone();
      const auto blocked = trtllm_bf16_block_layout(weight, gated);
      check(blocked.sizes() == at::IntArrayRef({e, 2 * k / 128, m, 64}), "blocked shape");
      check(blocked.data_ptr() == weight.data_ptr(), "layout is rewritten in place");
      const auto perm = reference_rows(m, gated);
      const auto bytes = original.view(at::kByte);       // [E, M, 2K]
      const auto out = blocked.contiguous().view(at::kByte);  // [E, 2K/128, M, 128]
      const auto* src = bytes.data_ptr<std::uint8_t>();
      const auto* dst = out.data_ptr<std::uint8_t>();
      for (std::int64_t x = 0; x < e; ++x)
        for (std::int64_t b = 0; b < 2 * k / 128; ++b)
          for (std::int64_t r = 0; r < m; ++r)
            for (std::int64_t j = 0; j < 128; ++j) {
              const auto d = ((x * (2 * k / 128) + b) * m + r) * 128 + j;
              const auto s = (x * m + perm[r]) * 2 * k + b * 128 + j;
              if (dst[d] != src[s])
                throw std::runtime_error("block layout byte mismatch gated=" + std::to_string(gated));
            }
    }
    std::cout << "TRT-LLM BF16 MoE layout and draft runner resolution OK\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
