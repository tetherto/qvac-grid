#pragma once

#include <ATen/ATen.h>
#include <tvm/ffi/c_api.h>
#include <cuda.h>

#include <cstdint>
#include <string>

#include "qvac_grid/kernels/aot_ops.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;

// Existing block-FP8 Triton kernel pipeline, with the legacy sgl-kernel
// CUTLASS component-test path. Routing and EP mapping belong to the dispatcher.
struct TritonRunnerInput final : RunnerInput { StandardDispatchOutput input; };
struct TritonRunnerOutput final : RunnerOutput { at::Tensor output; };
class TritonRunnerCore final : public MoeRunnerCore {
public:
  std::string runner_backend() const override { return "triton"; }
  std::unique_ptr<RunnerOutput> run(const RunnerInput& input, const MoeQuantInfo&) override {
    const auto& dispatched = dynamic_cast<const TritonRunnerInput&>(input).input;
    const auto& topk = std::get<StandardTopKOutput>(dispatched.topk_output);
    auto result = std::make_unique<TritonRunnerOutput>();
    result->output = forward(dispatched.hidden_states, topk.topk_weights, topk.topk_ids);
    return result;
  }
  TritonRunnerCore(TorchCheckpoint &checkpoint, std::string layer_prefix,
                     std::string common_ops_path, const at::Device &device,
                     std::int64_t first_expert, std::int64_t num_experts,
                     const MoeRunnerConfig &config, PackageKernels* kernels,
                     bool packaged_triton = false,
                     std::int64_t verify_width = 1, ModelWeights* weights = nullptr);

  [[nodiscard]] at::Tensor forward(const at::Tensor &hidden_states,
                                   const at::Tensor &topk_weights,
                                   const at::Tensor &local_topk_ids);

  [[nodiscard]] at::Tensor reference(const at::Tensor &hidden_states,
                                     const at::Tensor &topk_weights,
                                     const at::Tensor &local_topk_ids) const;

  void bind_weights(FusedMoE& layer) const;

private:
  std::int64_t hidden_, intermediate_, topk_;
  [[nodiscard]] at::Tensor
  forward_triton_decode(const at::Tensor &hidden_states,
                          const at::Tensor &topk_weights,
                          const at::Tensor &local_topk_ids);

  [[nodiscard]] at::Tensor
  forward_triton_prefill(const at::Tensor &hidden_states,
                           const at::Tensor &topk_weights,
                           const at::Tensor &local_topk_ids);
  void sum_reduce(const at::Tensor &expert_output, at::Tensor &output,
                  std::int64_t tokens, CUstream stream);
  // Per-token-group 8-bit quantization on the fused-MoE path: the sglang JIT
  // per_token_group_quant_flat kernel (BF16 -> FP8 E4M3, group 128, row-major
  // FP32 scales), packaged as a TVM-FFI module.
  void per_token_group_quant(const at::Tensor &input, at::Tensor &output_q,
                             at::Tensor &output_s) const;

  [[nodiscard]] at::Tensor
  forward_triton_target_verify(const at::Tensor &hidden_states,
                                 const at::Tensor &topk_weights,
                                 const at::Tensor &local_topk_ids);

  [[nodiscard]] at::Tensor
  dequantize_block_weight(const at::Tensor &weight,
                          const at::Tensor &scale) const;

  AotOps ops_;
  at::Device device_;
  std::int64_t first_expert_;
  std::int64_t num_experts_;
  at::Tensor w13_;
  at::Tensor w2_;
  at::Tensor w13_scale_;
  at::Tensor w2_scale_;
  // Triton-layout weights share storage with the transposed CUTLASS views.
  at::Tensor w13_triton_;
  at::Tensor w2_triton_;
  at::Tensor w13_scale_triton_;
  at::Tensor w2_scale_triton_;
  at::Tensor stride1_;
  at::Tensor output_stride1_;
  at::Tensor stride2_;
  at::Tensor output_stride2_;
  at::Tensor workspace_;
  at::Tensor a_ptrs_;
  at::Tensor b_ptrs_;
  at::Tensor output_ptrs_;
  at::Tensor a_scale_ptrs_;
  at::Tensor b_scale_ptrs_;
  at::Tensor expert_offsets_;
  at::Tensor problem_sizes1_;
  at::Tensor problem_sizes2_;
  // The Triton MoE path (moe_align_small_numel, fused_moe_kernel,
  // moe_sum_reduce_triton), compiled at run time by the block-quantized package.
  bool packaged_triton_{false};
  PackageKernels *kernels_{nullptr};
  TVMFFISafeCallType per_token_group_quant_{nullptr};
  TVMFFISafeCallType activation_filtered_{nullptr};
  // is_arch_support_pdl(), queried once: USE_GDC / GDC_EARLY / launch_pdl.
  bool pdl_supported_{false};
  at::Tensor sorted_token_ids_;
  at::Tensor aligned_expert_ids_;
  at::Tensor num_tokens_post_padded_;
  at::Tensor decode_input_q_;
  at::Tensor decode_input_scales_;
  at::Tensor decode_gate_up_;
  at::Tensor decode_intermediate_;
  at::Tensor decode_intermediate_q_;
  at::Tensor decode_intermediate_scales_;
  at::Tensor decode_expert_output_;
  at::Tensor decode_output_;
  std::int64_t verify_width_;
  at::Tensor target_verify_cumsum_;
  at::Tensor target_verify_sorted_token_ids_;
  at::Tensor target_verify_aligned_expert_ids_;
  at::Tensor target_verify_num_tokens_post_padded_;
  at::Tensor target_verify_input_q_;
  at::Tensor target_verify_input_scales_;
  at::Tensor target_verify_gate_up_;
  at::Tensor target_verify_intermediate_;
  at::Tensor target_verify_intermediate_q_;
  at::Tensor target_verify_intermediate_scales_;
  at::Tensor target_verify_expert_output_;
  at::Tensor target_verify_output_;
};

} // namespace qvac_grid
