#pragma once

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/quantization/mxfp8_quantize.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

namespace qvac_grid {

// MXFP8 block-scaled linear on SM100/SM103: Fp8LinearMethod serves [*,32]
// ue8m0 block-FP8 weights as MXFP8.
//
// Loading keeps the FP8 weight and converts its FP32 power-of-two scales to 128x4-interleaved UE8M0 bytes. Each call quantizes
// x, then runs mm_mxfp8 through CuteDSLMxfp8GemmRunner.
//
// With tuned_tactics, replay the package's recorded winner for
// (mxfp8_gemm, CuteDSLMxfp8GemmRunner, bucket(M), N, K); use the fallback
// on a miss. Without tuning, pin the fallback. Each bucket(M) resolves its
// kernel through the sidecar once; warm every bucket before CUDA graph capture.
class FlashinferMxfp8Linear final {
 public:
  // `weight` FP8 e4m3 [N, K]; `weight_scale` fp32 [ceil(N / block_n), K / 32].
  FlashinferMxfp8Linear(at::Tensor weight, const at::Tensor& weight_scale, std::int64_t block_n,
                        const PackageKernels& kernels, const AutotuneTable* tuning,
                        bool tuned_tactics);

  // x: [..., K] bf16 -> [..., N] bf16.
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const;
  // Swizzled MXFP8 input: [M,K] e4m3 values and 128x4-swizzled scales.
  [[nodiscard]] at::Tensor forward(const Mxfp8Activation& x) const;
  [[nodiscard]] Mxfp8Activation quantize(const at::Tensor& x_2d) const { return quantize_(x_2d); }

  [[nodiscard]] std::int64_t in_features() const noexcept { return in_features_; }
  [[nodiscard]] std::int64_t out_features() const noexcept { return out_features_; }
  [[nodiscard]] const at::Tensor& weight() const noexcept { return weight_; }
  // UE8M0 weight scales, 128x4-interleaved, flat uint8.
  [[nodiscard]] const at::Tensor& weight_scale() const noexcept { return weight_scale_; }

 private:
  struct Gemm {
    TVMFFISafeCallType function = nullptr;
    bool swap_ab = false;
    bool warp_splitk = false;
  };
  // The recipe entry of bucket `m`: its shape and the tuned winner, if any.
  std::string entry(std::int64_t m) const;
  const Gemm& gemm(std::int64_t m) const;

  const PackageKernels& kernels_;
  const AutotuneTable* tuning_;
  bool tuned_tactics_;
  at::Device device_;
  at::Tensor weight_, weight_scale_, alpha_;
  std::int64_t out_features_ = 0, in_features_ = 0;
  FlashinferMxfp8Quantizer quantize_;
  mutable std::mutex mutex_;
  mutable std::map<std::int64_t, Gemm> gemms_;
};

// The package's kernel_dispatch "mxfp8_dense_gemm" backend, or empty when
// the package declares none.
[[nodiscard]] std::string package_mxfp8_dense_gemm_backend(const PackageKernels& kernels);

}  // namespace qvac_grid
