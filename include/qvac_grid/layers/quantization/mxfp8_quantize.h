#pragma once

#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>

#include <array>
#include <cstdint>

namespace qvac_grid {

// MXFP8 activation: E4M3 [M,K] values and one UE8M0 scale per 32 K values.
// Swizzled128x4 is FlashInfer's flat, padded 128x4 scale layout for mm_mxfp8.
// Linear is row-major [M,K/32] for TRT-LLM MoE.
struct Mxfp8Activation {
  at::Tensor values;
  at::Tensor scales;
};

// The MXFP8 form a producer already holds for a BF16 tensor; an MXFP8 linear
// applied to that tensor takes it instead of quantizing.
struct Mxfp8Staged {
  const void* input = nullptr;
  std::int64_t rows = 0, k = 0;
  Mxfp8Activation activation;
};
inline Mxfp8Staged& mxfp8_staged() {
  thread_local Mxfp8Staged staged;
  return staged;
}
// The routed MoE input in MXFP8 with linear scales, gathered across attention
// DP ranks before the experts run; the method takes it for the matching
// placeholder instead of quantizing.
inline Mxfp8Staged& mxfp8_moe_staged() {
  thread_local Mxfp8Staged staged;
  return staged;
}

enum class Mxfp8ScaleLayout { Swizzled128x4, Linear };

// FlashInfer 0.7.4 mxfp8_quantize_cute_dsl for contiguous BF16
// [M,K] on SM100/SM103; K must be divisible by 32. The sidecar compiles
// both thread variants for this K and layout before graph capture. M remains
// dynamic; M == 0 launches nothing.
class FlashinferMxfp8Quantizer final {
 public:
  FlashinferMxfp8Quantizer(const PackageKernels& kernels, const at::Device& device,
                           std::int64_t k, Mxfp8ScaleLayout layout);
  [[nodiscard]] Mxfp8Activation operator()(const at::Tensor& input) const;
  [[nodiscard]] std::int64_t k() const noexcept { return k_; }
  [[nodiscard]] Mxfp8ScaleLayout layout() const noexcept { return layout_; }

 private:
  struct Variant {
    TVMFFISafeCallType function = nullptr;
    std::int64_t block_unit = 0;  // rows (128x4) or scale blocks (linear) per CTA
  };
  at::Device device_;
  std::int64_t k_;
  Mxfp8ScaleLayout layout_;
  int num_sms_ = 0;
  std::int64_t blocks_per_sm_ = 0, two_threads_threshold_ = 0;
  std::array<Variant, 2> variants_{};  // [0]: 4 threads per scale block, [1]: 2
};

// Expand FP32 block scales to
// per-row UE8M0 bytes [N,K/32]. Scales must be positive normal powers of two;
// otherwise the conversion throws and the layer stays off MXFP8.
[[nodiscard]] at::Tensor block_fp8_scale_to_mxfp8_e8m0(const at::Tensor& weight_scale,
                                                       std::int64_t n, std::int64_t k,
                                                       std::int64_t block_n);

// flashinfer.block_scale_interleave zero-pads uint8 [rows,cols] scales to
// 128x4 tiles and returns a flat interleaved buffer.
[[nodiscard]] at::Tensor swizzle_mxfp8_scales_128x4(const at::Tensor& scales);

}  // namespace qvac_grid
