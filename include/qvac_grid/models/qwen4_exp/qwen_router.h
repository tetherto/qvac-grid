#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <string>

#include "qvac_grid/kernels/aot_ops.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/moe/topk.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;

struct QwenTopKOutput {
  at::Tensor weights;
  at::Tensor indices;
  at::Tensor logits;
};

// The Qwen replicated router projection plus the AOT renormalized-softmax top-k
// operator.
class QwenRouter final {
public:
  QwenRouter(TorchCheckpoint &checkpoint, const AotOps &ops,
             std::string weight_name, std::int64_t selected_experts,
             const at::Device &device, bool fused_router = false,
             ModelWeights *weights = nullptr);

  [[nodiscard]] QwenTopKOutput forward(const at::Tensor &hidden_states) const;

  [[nodiscard]] const at::Tensor &weight() const noexcept { return gate_->param("weight").data; }

private:
  const AotOps *ops_;
  std::unique_ptr<ReplicatedLinear> gate_;
  std::unique_ptr<TopK> topk_;
  StandardTopKOutput route(const at::Tensor& hidden, at::Tensor logits) const;
  std::int64_t selected_experts_;
  // The fused Triton router (moe_fused_gate_triton) for decode and target
  // verify, compiled at run time by the Qwen4Exp kernel package.
  bool fused_router_{false};
  PackageKernels *kernels_{nullptr};
  // The module name, for debug_tensor_dump.
  std::string dump_name_;

};

} // namespace qvac_grid
