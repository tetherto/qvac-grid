#pragma once
#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/layers/moe/moe_gate.h"
#include "qvac_grid/layers/moe/quant_methods.h"
#include "qvac_grid/layers/linear/dense_gated_mlp.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include <c10/cuda/CUDAStream.h>
#include <optional>
#include <utility>
namespace qvac_grid {
// Rank-local MoE of a GLM5-Next layer. The caller owns TP reduction.
class Glm5NextMoE {
 public:
  Glm5NextMoE(ModelWeights&, const Glm5NextConfig&, const QuantizationConfig*,
      std::int64_t fused_shared_experts, const std::string& prefix,
      int64_t layer_id, PackageKernels&, const at::Device&, int64_t tp_rank, int64_t tp_size,
      std::string_view moe_runner_backend = "marlin",
      std::optional<c10::cuda::CUDAStream> alt_stream = std::nullopt, int64_t ep_size = 1,
      bool local_shared_experts = false);
  StandardTopKOutput route(const at::Tensor&, std::optional<int64_t> live = {}) const;
  at::Tensor forward(const at::Tensor&, std::optional<int64_t> live = {});
  FusedMoE& experts() { return *experts_; }
  // Attention DP with attention TP 1: the shared expert holds its full weights
  // on every rank and runs on the rank's own rows.
  [[nodiscard]] bool local_shared() const noexcept { return local_shared_; }
  [[nodiscard]] at::Tensor shared(const at::Tensor& x) const { return shared_experts_->forward(x); }
  // Router and routed experts, without the shared expert.
  [[nodiscard]] at::Tensor routed(const at::Tensor& x);
  // Rows quantized as the routed experts quantize them, and the experts their
  // router picked (int32 ids, fp32 weights with the routed scale): what a large
  // gather moves in place of the BF16 rows.
  // `scales_by_group`: the FP8 scales are [groups, rows], as the experts take them.
  struct Prequantized { at::Tensor values, scales, ids, weights; bool scales_by_group = false; };
  [[nodiscard]] bool prequantizes() const;
  // Whether prequantize() can hand out fp32 scales by group.
  [[nodiscard]] bool scales_by_group() const;
  [[nodiscard]] Prequantized prequantize(const at::Tensor& x, bool scales_by_group = false) const;
  // Experts per expert-parallel rank when rank r holds the global ids
  // [r, r + 1) * this, the same answer on every rank; otherwise 0.
  [[nodiscard]] std::int64_t experts_per_rank() const;
  [[nodiscard]] at::Tensor forward_prequantized(const Prequantized& rows, const at::Tensor& output = {});
 private:
  at::Tensor forward_normal_dual_stream(const at::Tensor&, std::optional<int64_t> live);
  std::optional<c10::cuda::CUDAStream> alt_stream_;
  MoEGate gate_;
  std::unique_ptr<AutotuneTable> tuning_;
  std::unique_ptr<DenseGatedMlp> shared_experts_;
  bool local_shared_ = false;
  std::unique_ptr<TopK> topk_;
  // The fused router's choice as ids and weights, for prequantized rows.
  std::unique_ptr<TopK> standard_topk_;
  std::unique_ptr<FusedMoE> experts_;
  // Checkpoint input scales of every routed expert, under expert parallelism.
  std::pair<at::Tensor, at::Tensor> input_scales_;
};
} // namespace qvac_grid
