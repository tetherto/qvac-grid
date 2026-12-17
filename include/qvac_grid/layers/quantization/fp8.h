#pragma once

#include "qvac_grid/utils/json.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/quantization/quantization_config.h"

#include <ATen/ATen.h>

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qvac_grid {

class FlashinferMxfp8Linear;
class PackageKernels;

// Fp8Config ("fp8"): an FP8-serialized checkpoint with block-quantized weights
// and dynamic activation scales. Per-tensor and per-channel FP8, static
// activation scales and MXFP8 ("mxfp8") are not supported and refuse to start
// by name. scale_fmt "ue8m0" selects power-of-two activation scales
// (act_scale_ue8m0).
class Fp8Config final : public QuantizationConfig {
 public:
  Fp8Config(bool is_checkpoint_fp8_serialized, std::string activation_scheme,
            std::vector<std::string> ignored_layers,
            std::optional<std::array<std::int64_t, 2>> weight_block_size,
            PackedModulesMapping packed_modules_mapping,
            std::optional<std::string> scale_fmt = std::nullopt);
  [[nodiscard]] static std::unique_ptr<Fp8Config> from_config(const json::Value& config);
  [[nodiscard]] std::string get_name() const override { return "fp8"; }
  [[nodiscard]] std::unique_ptr<LinearMethodBase> get_quant_method(
      const LinearBase& layer, std::string_view prefix) const override;
  [[nodiscard]] std::unique_ptr<FusedMoEMethodBase> get_quant_method(
      const FusedMoE& layer, std::string_view prefix) const override;
  // ModelConfig supplies expert storage independently of the dense FP8 path.
  bool is_fp4_experts = false;
  // The model resolves --fp8-gemm-backend before building layers: DeepGEMM
  // for auto/deep_gemm, MXFP8 for flashinfer_cutedsl with [*,32] ue8m0 weights.
  std::string fp8_gemm_runner_backend = "auto";
  // Replay the package's recorded MXFP8 tactics or pin the fallback tactic.
  bool mxfp8_tuned_tactics = false;
  [[nodiscard]] std::optional<std::array<std::int64_t, 2>> weight_block_size() const override {
    return weight_block_size_;
  }
  [[nodiscard]] bool is_checkpoint_fp8_serialized() const noexcept {
    return is_checkpoint_fp8_serialized_;
  }
  [[nodiscard]] const std::vector<std::string>& ignored_layers() const noexcept {
    return ignored_layers_;
  }
  [[nodiscard]] const std::optional<std::string>& scale_fmt() const noexcept {
    return scale_fmt_;
  }

 private:
  bool is_checkpoint_fp8_serialized_;
  std::string activation_scheme_;
  std::vector<std::string> ignored_layers_;
  std::optional<std::array<std::int64_t, 2>> weight_block_size_;
  PackedModulesMapping packed_modules_mapping_;
  std::optional<std::string> scale_fmt_;
};

// Fp8LinearMethod for block-quantized weights: an FP8 weight [N, K] and its
// fp32 block scales weight_scale_inv [ceil(N/bn), ceil(K/bk)]. apply takes
// the DeepGEMM path: the activation is quantized per token and K group, with
// column-major, TMA-aligned exact fp32 scales, or with row-major power-of-two
// fp32 scales when the config's scale_fmt is "ue8m0" (act_scale_ue8m0), then
// DeepGEMM's fp8_gemm_nt runs. The package must provide DeepGEMM; shapes
// DeepGEMM does not take and unsupported block sizes are refused when the
// weights are processed.
// [32,32] and [128,128] use the corresponding FP32-scale SM90 recipe. On a
// package whose DeepGEMM takes UE8M0 scales (package_deep_gemm_scale_ue8m0,
// SM100), [128,128] weights are requantized when processed
// (requant_block_scale_ue8m0_for_deepgemm) and apply runs the packed UE8M0
// fp8_gemm_nt; [32,32] is refused there.
// With flashinfer_cutedsl and [*,32] ue8m0 weights, block_fp8_as_mxfp8
// builds an MXFP8 view for FlashinferMxfp8Linear. The package must declare
// kernel_dispatch "mxfp8_dense_gemm".
class Fp8LinearMethod final : public LinearMethodBase {
 public:
  explicit Fp8LinearMethod(const Fp8Config& quant_config);
  ~Fp8LinearMethod() override;
  void create_weights(LinearBase& layer, std::int64_t input_size_per_partition,
                      const std::vector<std::int64_t>& output_partition_sizes,
                      std::int64_t input_size, std::int64_t output_size,
                      at::ScalarType params_dtype) override;
  void process_weights_after_loading(LinearBase& layer) override;
  [[nodiscard]] at::Tensor apply(const LinearBase& layer, const at::Tensor& x,
                                 const std::optional<at::Tensor>& bias) const override;
  // self.w8a8_block_fp8_linear: the method's block-FP8 linear
  // (dispatch_w8a8_block_fp8_linear with its block size and act_scale_ue8m0)
  // on any weight and scale of the method's layout. apply runs it on the
  // layer's parameters; callers that stack several layers' weights (DSpark's
  // CommitKvProj) run it on the stacked tensors.
  [[nodiscard]] at::Tensor w8a8_block_fp8_linear(const PackageKernels& kernels,
                                                 const at::Tensor& input, const at::Tensor& weight,
                                                 const at::Tensor& weight_scale,
                                                 const std::optional<at::Tensor>& bias) const;
  [[nodiscard]] std::string_view name() const noexcept override { return "Fp8LinearMethod"; }
  [[nodiscard]] const QuantizationConfig* quant_config() const noexcept override {
    return &quant_config_;
  }
  // block_fp8_as_mxfp8 serves block weights as MXFP8.
  [[nodiscard]] bool block_fp8_as_mxfp8() const noexcept { return block_fp8_as_mxfp8_; }
  // MXFP8 view built by process_weights_after_loading, or null. Producers of
  // Mxfp8SwizzledInput call forward(const Mxfp8Activation&) directly.
  [[nodiscard]] const FlashinferMxfp8Linear* mxfp8_linear() const noexcept {
    return mxfp8_.get();
  }

 private:
  const Fp8Config& quant_config_;
  std::array<std::int64_t, 2> weight_block_size_{};
  bool act_scale_ue8m0_ = false;
  bool block_fp8_as_mxfp8_ = false;
  at::ScalarType orig_dtype_ = at::kBFloat16;
  std::unique_ptr<FlashinferMxfp8Linear> mxfp8_;
};

// Accept auto, deep_gemm and flashinfer_cutedsl for block-FP8 linears.
// Reject other fp8_gemm_runner_backend values by name.
[[nodiscard]] std::string validate_fp8_gemm_runner_backend(std::string_view requested);

// Per-token-group FP8 quantization of contiguous BF16 [M, K] for the DeepGEMM
// block-FP8 path: FP8 e4m3 values and fp32 scales, one per token and
// `group_size` columns. The two SM90 variants:
// - scale_ue8m0 false (column_major_scales and scale_tma_aligned): exact
//   amax/448 scales, column-major in a TMA-aligned allocation, from the
//   package's PerTokenGroupQuantFlatKernel module;
// - scale_ue8m0 true (act_scale_ue8m0, neither column-major nor aligned):
//   power-of-two scales 2^ceil(log2(amax/448)) stored as fp32, row-major
//   [M, K / group_size] ("row-major UE8M0"), from the package's
//   PerTokenGroupQuant8bitV2Kernel module, the kernel for fp32 UE8M0 scales.
//   Packed int32 UE8M0 scales (SM100 DeepGEMM) come from
//   per_token_group_quant_fp8_packed_ue8m0 below.
[[nodiscard]] std::pair<at::Tensor, at::Tensor> per_token_group_quant_fp8(
    const PackageKernels& kernels, const at::Tensor& input, std::int64_t group_size,
    bool scale_ue8m0 = false);

// For SM90 packages that ship the first-party
// per_token_group_quant_ue8m0_mn_major module: the scale_ue8m0 call above
// with its power-of-two fp32 scales already MN-major and TMA-aligned
// ([K / group_size, align(M, 4)] storage viewed [M, K / group_size]), the
// layout fp8_gemm_nt's transpose_fp32 produces from the row-major ones. Same
// FP8 codes and scale values, one launch instead of the quantizer's and the
// transpose's.
[[nodiscard]] std::pair<at::Tensor, at::Tensor> per_token_group_quant_fp8_ue8m0_mn_major(
    const PackageKernels& kernels, const at::Tensor& input, std::int64_t group_size);

// deepgemm_w8a8_block_fp8_linear_with_fallback's DeepGEMM path for contiguous
// BF16 input_2d [M, K], an FP8 weight [N, K] and its fp32
// [ceil(N/group_size), K/group_size] block scales (block [group_size,
// group_size], 128 or 32): the activation is quantized per token and
// group_size columns (block_size[1]), with UE8M0 scales when act_scale_ue8m0
// (Fp8LinearMethod for a checkpoint whose scale_fmt is "ue8m0"), and
// DeepGEMM's fp8_gemm_nt runs on the kernels' DeepGEMM. Returns BF16 [M, N].
// With UE8M0 scales and the package's MN-major quantizer, the activation
// scales are written in the GEMM's layout directly (no transpose launch).
// A weight_scale that is packed UE8M0 (int32, see requant_weight_ue8m0)
// selects the packed path instead: the activation is quantized with
// per_token_group_quant_fp8_packed_ue8m0 (whatever act_scale_ue8m0 is) and
// DeepGEMM's SM100 fp8_gemm_nt runs (DeepGemmAot::fp8_gemm_ue8m0);
// group_size must be 128.
[[nodiscard]] at::Tensor deepgemm_w8a8_block_fp8_linear(
    const PackageKernels& kernels, const at::Tensor& input_2d, const at::Tensor& weight,
    const at::Tensor& weight_scale, bool act_scale_ue8m0, std::int64_t group_size = 128);

// ---- UE8M0 DeepGEMM (SM100 family) ----------------------------------------
//
// The kernel package, not the device, selects UE8M0 scales: its
// kernel_dispatch data declares
//   "block_fp8_gemm": {"backend": "deep_gemm", "scale_fmt": "ue8m0_packed"}
// and must ship the packed activation quantizer
// (per_token_group_quant_bf16_t_fp8_e4m3_t_128_true_true_false_true_false_true_flat).
// Packages without the entry keep the FP32-scale path above.
[[nodiscard]] bool package_deep_gemm_scale_ue8m0(const PackageKernels& kernels);

// Whether a layer's weight is requantized for UE8M0 scales, from its output
// dtype and weight shape: the package's DeepGEMM takes UE8M0 scales, the
// block size is set, the output is BF16 and DeepGEMM runs the shape
// (N % 64 == 0, K % 128 == 0).
[[nodiscard]] bool should_deepgemm_weight_requant_ue8m0(
    const PackageKernels& kernels, const std::optional<std::array<std::int64_t, 2>>& block_size,
    at::ScalarType output_dtype, std::int64_t n, std::int64_t k);

// Dequantizes block FP8: x_q in fp32 times the block scales repeated to
// [.., N, K], cast to `dtype`.
[[nodiscard]] at::Tensor block_quant_dequant(const at::Tensor& x_q_block, const at::Tensor& x_s,
                                             const std::array<std::int64_t, 2>& block_size,
                                             at::ScalarType dtype);
// Quantizes a weight with one power-of-two scale per [128, 128] block:
// BF16 [.., N, K] to FP8 e4m3 and fp32 power-of-two block scales
// [.., ceil(N/128), ceil(K/128)] (ceil_to_ue8m0(amax / 448), amax floored at
// 1e-4).
[[nodiscard]] std::pair<at::Tensor, at::Tensor> quant_weight_ue8m0(
    const at::Tensor& weight_dequant, const std::array<std::int64_t, 2>& block_size);
// Packs block scales for DeepGEMM: fp32 power-of-two block scales
// [.., ceil(MN/128), G] broadcast to one row per MN index and packed four
// UE8M0 bytes per int32, MN-major and TMA-aligned: [.., MN, ceil(G/4)] with
// strides (1, align(MN, 4)); the bytes past G are zero.
[[nodiscard]] at::Tensor transform_scale_ue8m0(const at::Tensor& sf, std::int64_t mn);
// The inverse of transform_scale_ue8m0: the fp32 block scales
// [ceil(MN/128), 4 * ceil(G/4)] back from a packed tensor; it rechecks that
// the packed tensor is what transform_scale_ue8m0 makes of them.
[[nodiscard]] at::Tensor inverse_transform_scale_ue8m0(const at::Tensor& sf_packed,
                                                       std::int64_t mn);
// Requantizes a block-FP8 weight ([128, 128] blocks, 2D or stacked
// [.., N, K]): dequantize to BF16, quant_weight_ue8m0, then pack the scales
// with transform_scale_ue8m0. Returns the new FP8 weight and the int32
// scales DeepGemmAot::fp8_gemm_ue8m0 reads.
[[nodiscard]] std::pair<at::Tensor, at::Tensor> requant_weight_ue8m0(
    const at::Tensor& weight, const at::Tensor& weight_scale_inv,
    const std::array<std::int64_t, 2>& block_size);
// requant_block_scale_ue8m0_for_deepgemm for a block-FP8 layer's parameters
// (the weight-load hook): when should_deepgemm_weight_requant_ue8m0 holds
// and the scales are not UE8M0 yet, requantizes `weight` and
// `weight_scale_inv` in place (requant_weight_ue8m0) and sets
// weight_scale_inv.format_ue8m0. Returns whether it requantized.
// Fp8LinearMethod::process_weights_after_loading calls it; model code calls
// it for block-FP8 weights it owns outside a LinearBase.
bool requant_block_scale_ue8m0_for_deepgemm(const PackageKernels& kernels, Parameter& weight,
                                            Parameter& weight_scale_inv,
                                            const std::optional<std::array<std::int64_t, 2>>&
                                                weight_block_size,
                                            at::ScalarType output_dtype);

// Quantizes activations per token and group on SM100: FP8 e4m3 codes and
// UE8M0 scales packed four per int32, [M, ceil(G/4)] with strides
// (1, align(M, 4)), by the package's per_token_group_quant module for packed
// column-major scales.
// Contiguous CUDA BF16 [M, K] input; K / group_size must be a multiple of 4
// (the module the packages ship is the aligned one).
[[nodiscard]] std::pair<at::Tensor, at::Tensor> per_token_group_quant_fp8_packed_ue8m0(
    const PackageKernels& kernels, const at::Tensor& input, std::int64_t group_size);

}  // namespace qvac_grid
