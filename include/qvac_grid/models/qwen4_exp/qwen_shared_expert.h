#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <string>

#include "qvac_grid/kernels/aot_ops.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;

class QwenSharedExpert final {
 public:
  // The shared expert MLP under tensor parallelism: gate/up are a
  // MergedColumnParallelLinear and down a RowParallelLinear with
  // reduce_results=False, so each rank computes a partial shared output that
  // the MoE block adds into the routed partial before the TP all-reduce.
  // The shared_expert_gate stays replicated.
  QwenSharedExpert(
      TorchCheckpoint& checkpoint,
      std::string layer_prefix,
      std::string common_ops_path,
      const at::Device& device,
      bool fused_gate_add = false,
      std::int64_t tensor_parallel_rank = 0,
      std::int64_t tensor_parallel_size = 1, ModelWeights *weights = nullptr);

  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden_states) const;
  [[nodiscard]] at::Tensor forward_ungated(
      const at::Tensor& hidden_states) const;
  void gate_add_inplace(
      const at::Tensor& hidden_states,
      const at::Tensor& shared_output,
      at::Tensor& routed_output) const;
  // The same rank-partial output as forward(), from the unfused weights.
  [[nodiscard]] at::Tensor reference(const at::Tensor& hidden_states) const;

 private:
  AotOps ops_;
  at::Device device_;
  std::unique_ptr<MergedColumnParallelLinear> gate_up_proj_;
  std::unique_ptr<RowParallelLinear> down_proj_;
  std::unique_ptr<ReplicatedLinear> shared_expert_gate_;
  // The fused Triton gate/sigmoid/mul/add, compiled at run time by the Qwen4Exp
  // kernel package.
  bool fused_gate_add_{false};
  PackageKernels* kernels_{nullptr};
  // is_arch_support_pdl(), queried once: USE_PDL and launch_pdl.
  bool pdl_supported_{false};
};

}  // namespace qvac_grid
