// Check MXFP8 weight layout against fp8_utils.block_fp8_scale_to_mxfp8_e8m0
// and flashinfer.block_scale_interleave, plus Fp8LinearMethod's backend flags.
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/quantization/mxfp8_quantize.h"

#include <ATen/ATen.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace qvac_grid;

namespace {

void require(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error(what);
}

template <typename F>
bool rejects(F&& call) {
  try {
    (void)call();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  try {
    // [N=200, K=96] with [32, 32] blocks has [7, 3] power-of-two scales.
    const std::int64_t n = 200, k = 96, block_n = 32;
    auto exponents = at::arange(-10, 11, at::kInt).narrow(0, 0, 21).reshape({7, 3});
    auto scale = at::pow(at::full({7, 3}, 2.0f), exponents.to(at::kFloat));
    auto e8m0 = block_fp8_scale_to_mxfp8_e8m0(scale, n, k, block_n);
    require(e8m0.sizes() == at::IntArrayRef({n, k / 32}) && e8m0.scalar_type() == at::kByte,
            "e8m0 shape/dtype");
    for (std::int64_t row = 0; row < n; ++row)
      for (std::int64_t col = 0; col < k / 32; ++col)
        require(e8m0[row][col].item<int>() == 127 + exponents[row / block_n][col].item<int>(),
                "e8m0 code differs from the block exponent");
    // MXFP8 scales must be positive powers of two.
    require(rejects([&] {
      auto bad = scale.clone(); bad[0][0] = 3.0f;
      return block_fp8_scale_to_mxfp8_e8m0(bad, n, k, block_n);
    }), "non-power-of-two scale accepted");
    require(rejects([&] {
      auto bad = scale.clone(); bad[1][2] = -1.0f;
      return block_fp8_scale_to_mxfp8_e8m0(bad, n, k, block_n);
    }), "negative scale accepted");
    require(rejects([&] { return block_fp8_scale_to_mxfp8_e8m0(scale, n, 80, block_n); }),
            "K not divisible by 32 accepted");

    // FlashInfer's 128x4 interleave pads with zeros to [256, 4].
    const auto rows = e8m0.size(0), cols = e8m0.size(1);
    auto swizzled = swizzle_mxfp8_scales_128x4(e8m0);
    const std::int64_t padded_cols = 4;
    require(swizzled.dim() == 1 && swizzled.numel() == 256 * padded_cols, "swizzled size");
    for (std::int64_t r = 0; r < 256; ++r)
      for (std::int64_t c = 0; c < padded_cols; ++c) {
        const auto index = ((r / 128) * (padded_cols / 4) + c / 4) * 512 + (r % 32) * 16 +
                           ((r % 128) / 32) * 4 + c % 4;
        const int expected = r < rows && c < cols ? e8m0[r][c].item<int>() : 0;
        require(swizzled[index].item<int>() == expected, "128x4 interleave index");
      }

    // Fp8LinearMethod accepts ported --fp8-gemm-backend values and rejects others.
    require(validate_fp8_gemm_runner_backend("") == "auto", "empty backend");
    require(validate_fp8_gemm_runner_backend("flashinfer_cutedsl") == "flashinfer_cutedsl",
            "flashinfer_cutedsl");
    require(validate_fp8_gemm_runner_backend("deep_gemm") == "deep_gemm", "deep_gemm");
    require(rejects([] { return validate_fp8_gemm_runner_backend("triton"); }), "triton accepted");
    require(rejects([] { return validate_fp8_gemm_runner_backend("nope"); }), "unknown accepted");
    std::cout << "PASS MXFP8 weight scale re-layout and FP8 GEMM backend contract\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
