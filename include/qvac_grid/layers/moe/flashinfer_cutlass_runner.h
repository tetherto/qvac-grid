#pragma once

#include <ATen/ATen.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {
// ModelOpt's shared FP8 blockscale parameter layout (also retained by Marlin).
at::Tensor swizzle_nvfp4_block_scale(const at::Tensor& scale);

// ModelOpt NVFP4 (group-16 W4A4) block-quantized routed experts executed by the
// runtime-compiled FlashInfer CUTLASS fused-MoE module (TensorRT-LLM's CUTLASS
// MoE runner instantiated for the selected SM architecture). One instance owns
// a contiguous rank-local expert range; the kernel receives global expert ids
// with the expert-parallel rank and filters foreign routes itself.
//
// Weight preparation: packed FP4 pairs are viewed as int64, FP8 block scales
// are swizzled into the 128x4 interleaved layout and viewed as int32, and
// per-expert alphas are the product of the (expert-shared) activation scale
// and the global weight scale.
class FlashinferCutlassRunner final {
 public:
  FlashinferCutlassRunner(
      TorchCheckpoint& checkpoint,
      std::string layer_prefix,
      std::string fused_moe_module_path,
      const at::Device& device,
      std::int64_t first_expert,
      std::int64_t num_experts,
      const MoeRunnerConfig& config, ModelWeights* weights = nullptr);
  ~FlashinferCutlassRunner();

  FlashinferCutlassRunner(const FlashinferCutlassRunner&) = delete;
  FlashinferCutlassRunner& operator=(const FlashinferCutlassRunner&) = delete;

  [[nodiscard]] at::Tensor forward(
      const at::Tensor& hidden_states,
      const at::Tensor& topk_weights,
      const at::Tensor& local_topk_ids,
      const at::Tensor& global_topk_ids);

  [[nodiscard]] at::Tensor reference(
      const at::Tensor& hidden_states,
      const at::Tensor& topk_weights,
      const at::Tensor& local_topk_ids,
      const at::Tensor& global_topk_ids) const;

  void bind_weights(FusedMoE& layer) const;

  // Diagnostic: evaluate the reference with the gate/up halves exchanged to
  // detect a mismatched fused-activation convention.
  void set_reference_swap_gate_up(bool swap) noexcept {
    reference_swap_gate_up_ = swap;
  }

  [[nodiscard]] std::int64_t first_expert() const noexcept { return first_expert_; }
  [[nodiscard]] std::int64_t num_experts() const noexcept { return num_experts_; }

 private:
  std::int64_t hidden_, intermediate_, topk_;
  void ensure_workspace(std::int64_t rows);
  [[nodiscard]] at::Tensor dequantize_expert(
      const at::Tensor& packed,
      const at::Tensor& block_scale,
      double global_scale) const;

  at::Device device_;
  std::int64_t first_expert_;
  std::int64_t num_experts_;
  std::int64_t total_experts_;
  std::int64_t ep_size_;
  std::int64_t ep_rank_;

  // Packed FP4 weights: uint8 [E, 2I, K/2] and [E, K, I/2] with int64 views.
  at::Tensor w13_packed_;
  at::Tensor w2_packed_;
  at::Tensor w13_int64_;
  at::Tensor w2_int64_;
  // FP8 block scales in checkpoint layout (reference) and swizzled int32 views.
  at::Tensor w13_block_scale_;
  at::Tensor w2_block_scale_;
  at::Tensor w13_block_scale_swizzled_;
  at::Tensor w2_block_scale_swizzled_;
  at::Tensor w13_block_scale_int32_;
  at::Tensor w2_block_scale_int32_;
  // Global scales: per-expert weight_scale_2 and expert-shared input scales.
  at::Tensor w13_weight_scale_2_;
  at::Tensor w2_weight_scale_2_;
  at::Tensor w13_alpha_;
  at::Tensor w2_alpha_;
  at::Tensor w13_input_scale_quant_;
  at::Tensor w2_input_scale_quant_;
  double w13_input_scale_{};
  double w2_input_scale_{};

  void* module_handle_{nullptr};
  std::optional<tvm::ffi::Module> runner_;
  tvm::ffi::Function run_moe_;
  tvm::ffi::Function workspace_size_;
  tvm::ffi::Array<tvm::ffi::Tensor> quant_scales_;
  at::Tensor workspace_;
  std::int64_t workspace_rows_{0};
  bool reference_swap_gate_up_{false};
  // FlashInfer's cutlass_fused_moe default enable_pdl (device_support_pdl):
  // compute capability major >= 9, queried once.
  bool pdl_supported_{false};
};

}  // namespace qvac_grid
