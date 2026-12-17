#pragma once

#include "qvac_grid/kernels/autotune_table.h"
#include "qvac_grid/layers/linear/linear_partition.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

#include <ATen/ATen.h>

#include <string>
#include <memory>
#include <utility>
#include <map>
#include <vector>

namespace qvac_grid {

// NVFP4 activation: packed e2m1 values [M, K/2] (uint8) and the 128x4
// swizzled e4m3 block scales as uint8 [roundup(M, 128), roundup(K/16, 4)].
struct Nvfp4Activation {
  at::Tensor values;
  at::Tensor scales;
};

// FlashInfer SM10x BF16 quantization. Dense GEMM consumes 128x4 scales;
// TRT-LLM MoE consumes linear scales. The package sidecar compiles the
// quantization function before capture; all tensor values remain runtime
// inputs.
enum class Nvfp4ScaleLayout { Swizzled128x4, Linear };
class FlashinferNvfp4Quantizer final {
 public:
  FlashinferNvfp4Quantizer(const PackageKernels&, const at::Device&,
                          std::int64_t k, Nvfp4ScaleLayout);
  [[nodiscard]] Nvfp4Activation operator()(const at::Tensor& input,
                                           const at::Tensor& global_scale) const;
 private:
  at::Device device_;
  std::int64_t k_, block_unit_ = 0, blocks_per_sm_ = 0;
  int num_sms_ = 0;
  Nvfp4ScaleLayout layout_;
  TVMFFISafeCallType function_ = nullptr;
};

// ModelOpt NVFP4 W4A4 linear on SM12x: FlashInfer fp4_quantize (CUDA backend,
// 120f module) followed by fp4_gemm, which first tries the Kernel Design
// Agents Qwen3.x GEMM (compute capability 12.0 only: one CuTe DSL module per
// qualified (M, K, N), resolved when the layer is built, from the package or
// compiled at run time), and otherwise runs mm_fp4 with the CUTLASS SM120
// block-scaled GEMM at the recorded autotuner tactic, or the fallback tactic
// -1 for an untuned bucket (the lm_head always).
class ModelOptFp4Linear final {
 public:
  // `shards` are checkpoint module prefixes concatenated along the output
  // dimension (gate_proj + up_proj -> gate_up_proj).
  ModelOptFp4Linear(TorchCheckpoint& checkpoint, const std::vector<std::string>& shards,
                    const PackageKernels& kernels, const AutotuneTable& tuning,
                    const at::Device& device, LinearPartition partition = {});
  // ModelOptFp4LinearMethod.process_weights_after_loading (W4A4) from the
  // loaded parameters: `weight` uint8 [N, K/2], `weight_scale` e4m3
  // [N, K/16], and one fp32 weight_scale_2 and input_scale per shard.
  ModelOptFp4Linear(at::Tensor weight, const at::Tensor& weight_scale,
                    const at::Tensor& weight_scale_2, const at::Tensor& input_scale,
                    const PackageKernels& kernels, const AutotuneTable& tuning,
                    const at::Device& device, std::string backend = "flashinfer_cutlass");

  // x: [M, K] bf16 contiguous -> [M, N] bf16.
  [[nodiscard]] at::Tensor forward(const at::Tensor& x) const;
  // Input already quantized with this layer's input_scale_inv (the fused
  // SiLU x mul + NVFP4 quantization feeding down_proj).
  [[nodiscard]] at::Tensor forward(const Nvfp4Activation& x) const;
  [[nodiscard]] Nvfp4Activation quantize(const at::Tensor& x) const;
  // The CuTe DSL quantizer waits on its programmatic dependency before reading.
  [[nodiscard]] bool quantizer_waits_for_input() const { return cute_quantize_ != nullptr; }

  [[nodiscard]] std::int64_t in_features() const noexcept { return in_features_; }
  [[nodiscard]] std::int64_t out_features() const noexcept { return out_features_; }
  // 1 / max(input_scale), fp32 [1]: the global scale of this layer's input.
  [[nodiscard]] const at::Tensor& input_scale_inv() const noexcept {
    return input_scale_inv_;
  }
  // The 128x4-swizzled block scales.
  [[nodiscard]] const at::Tensor& weight_scale() const noexcept { return weight_scale_; }

 private:
  void initialize(at::Tensor weight, const at::Tensor& weight_scale,
                  const at::Tensor& weight_scale_2, const at::Tensor& input_scale_per_shard);

  const PackageKernels& kernels_;
  const AutotuneTable& tuning_;
  at::Device device_;
  std::int64_t in_features_ = 0;
  std::int64_t out_features_ = 0;
  at::Tensor weight_;           // uint8 [N, K/2]
  at::Tensor weight_scale_;     // uint8 [roundup(N,128), roundup(K/16,4)], 128x4
  at::Tensor alpha_;            // fp32 0-dim: max(input_scale) * max(weight_scale_2)
  at::Tensor input_scale_inv_;  // fp32 [1]
  // KDA GEMM entry points by M (SM 12.0, qualified shapes only).
  std::map<std::int64_t, TVMFFISafeCallType> kda_gemm_;
  std::string backend_ = "flashinfer_cutlass";
  std::unique_ptr<FlashinferNvfp4Quantizer> cute_quantize_;
  struct CuteGemm { TVMFFISafeCallType function = nullptr; bool swap_ab = false; };
  mutable std::map<std::int64_t, CuteGemm> cute_gemm_;
};

// Fused SiLU(gate) * up + NVFP4 quantization of a gate_up output
// ([M, 2I] bf16) with `global_scale` (the consuming layer's input_scale_inv):
// FlashInfer silu_and_mul_scaled_nvfp4_experts_quantize with one expert; the
// scales come back in the kernel buffer's own uint8 order.
[[nodiscard]] Nvfp4Activation silu_and_mul_nvfp4_quantize(
    const PackageKernels& kernels, const at::Tensor& gate_up,
    const at::Tensor& global_scale);

// FlashInfer's shared mm_fp4 workspace (DEFAULT_WORKSPACE_SIZE), one per device.
at::Tensor flashinfer_mm_fp4_workspace(const at::Device& device);

}  // namespace qvac_grid
