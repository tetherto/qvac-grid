// The Qwen4Exp hyperconnection's opt-in fused kernels against the kernels
// they replace, on a checkpoint's weights:
//
// - --enable-fused-hc-up-mix: the mix above 16 rows with the up projection,
//   sigmoid gate and stream mean in one kernel (qvac_grid.hyperconnection_up_mix)
//   against the GEMM and Inductor mean kernel; bit-identical mixed rows at
//   decode, verify and prefill row counts.
// - --enable-fused-hc-combine-gate: a chain of three linked hyperconnections
//   (attention, MLP, next layer's attention), each combine offering the next
//   mix its norm and gate sums (hc_combine_norm_gate), against the same chain
//   with hc_combine and grouped_gemma_rmsnorm; bit-identical combined
//   streams, normalized inputs and mixes.
#include <ATen/ATen.h>
#include <torch/torch.h>

#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/runtime_options.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

namespace {

constexpr std::int64_t kBranches = 4;
constexpr std::int64_t kHidden = 2560;

bool report(const std::string& label, const at::Tensor& expected, const at::Tensor& actual) {
  const bool same = expected.sizes() == actual.sizes() && at::equal(expected, actual);
  std::cout << label << " identical=" << (same ? "true" : "false");
  if (!same && expected.sizes() == actual.sizes()) {
    const at::Tensor difference = (actual.to(at::kFloat) - expected.to(at::kFloat)).abs();
    std::cout << " differing=" << (actual != expected).sum().item<std::int64_t>()
              << " max_abs=" << difference.max().item<double>();
  }
  std::cout << "\n";
  return same;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3) {
      std::cerr << "usage: " << argv[0] << " MODEL_DIRECTORY QWEN_KERNEL_MANIFEST\n";
      return 2;
    }
    if (!torch::cuda::is_available()) throw std::runtime_error("CUDA unavailable");
    const at::Device device(at::kCUDA, 0);
    (void)qvac_grid::qwen_package_kernels(device.index(), argv[2]);
    torch::manual_seed(20261215);
    qvac_grid::TorchCheckpoint checkpoint(argv[1]);
    const auto options = at::TensorOptions().device(device).dtype(at::kFloat);
    // Hidden-state scale streams and block outputs, as the residual carries them.
    const auto streams = [&](std::int64_t rows) {
      return (at::randn({rows, kBranches * kHidden}, options) * 4.0).to(at::kBFloat16);
    };
    const auto block = [&](std::int64_t rows) {
      return (at::randn({rows, kHidden}, options) * 2.0).to(at::kBFloat16);
    };
    const auto make = [&](bool up_mix, bool combine_gate, const std::string& layer) {
      qvac_grid::set_fused_hc_up_mix(up_mix);
      qvac_grid::set_fused_hc_combine_gate(combine_gate);
      auto made = std::make_unique<qvac_grid::QwenHyperConnection>(
          checkpoint, "model.language_model.layers." + layer, device, true, kBranches, kHidden, 320,
          1.0e-6, true);
      qvac_grid::set_fused_hc_up_mix(false);
      qvac_grid::set_fused_hc_combine_gate(false);
      return made;
    };
    bool identical = true;
    std::int64_t compared = 0;

    for (const std::string layer : {"0.attn_hyper_connection.", "5.mlp_hyper_connection."}) {
      const auto reference = make(false, false, layer);
      const auto fused = make(true, false, layer);
      for (const std::int64_t rows : {17, 32, 63, 128, 500, 2048, 8192}) {
        const at::Tensor input = streams(rows);
        identical = report("up_mix layer=" + layer + " rows=" + std::to_string(rows),
                           reference->mix(input).mixed, fused->mix(input).mixed) &&
                    identical;
        ++compared;
      }
    }

    // Three linked hyperconnections per side; the fused side's first combine
    // reduces its own gate, the second takes the carried sums.
    const std::vector<std::string> chain = {"3.attn_hyper_connection.", "3.mlp_hyper_connection.",
                                            "4.attn_hyper_connection."};
    std::vector<std::unique_ptr<qvac_grid::QwenHyperConnection>> stock;
    std::vector<std::unique_ptr<qvac_grid::QwenHyperConnection>> gated;
    for (const auto& layer : chain) {
      stock.push_back(make(false, false, layer));
      gated.push_back(make(false, true, layer));
    }
    for (std::size_t i = 0; i + 1 < chain.size(); ++i) {
      stock[i]->set_next_mix(stock[i + 1].get());
      gated[i]->set_next_mix(gated[i + 1].get());
    }
    for (const std::int64_t rows : {33, 128, 500, 2048, 8192}) {
      const at::Tensor input = streams(rows);
      const at::Tensor first_block = block(rows);
      const at::Tensor second_block = block(rows);
      const auto run = [&](const auto& side) {
        auto mixed = side[0]->mix(input);
        const at::Tensor first = side[0]->combine(first_block, mixed.residuals);
        auto second_mix = side[1]->mix(first);
        const at::Tensor second = side[1]->combine(second_block, second_mix.residuals);
        auto third_mix = side[2]->mix(second);
        return std::vector<at::Tensor>{first, second_mix.residuals.normalized, second_mix.mixed, second,
                                       third_mix.residuals.normalized, third_mix.mixed};
      };
      const auto expected = run(stock);
      const auto actual = run(gated);
      const char* names[] = {"combined", "next_normalized", "next_mixed",
                             "carried_combined", "last_normalized", "last_mixed"};
      for (std::size_t i = 0; i < expected.size(); ++i) {
        identical = report(std::string("combine_gate ") + names[i] + " rows=" + std::to_string(rows),
                           expected[i], actual[i]) &&
                    identical;
        ++compared;
      }
    }
    std::cout << "component=hc_fused_kernels\ncases=" << compared
              << "\nbit_identical=" << (identical ? "true" : "false") << "\n";
    return identical ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
