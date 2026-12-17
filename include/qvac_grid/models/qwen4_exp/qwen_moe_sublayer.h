#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/models/qwen4_exp/qwen_expert_parallel.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/models/qwen4_exp/qwen_hyperconnection.h"
#include "qvac_grid/models/qwen4_exp/qwen_shared_expert.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class QwenDpRows;

struct QwenMoeSublayerOutput {
  at::Tensor branches;
  at::Tensor mixed_hidden;
  // The block output after the TP all-reduce (routed plus gated shared).
  at::Tensor routed_output;
  // This rank's ungated TP-partial shared-expert output.
  at::Tensor shared_output;
};

// Complete Qwen4Exp MLP block: hyperconnection input mix, distributed
// FP8 experts, gated BF16 shared expert, and hyperconnection residual combine.
class QwenMoeSublayer final {
 public:
  QwenMoeSublayer(
      TorchCheckpoint& checkpoint,
      std::string layer_prefix,
      const QwenModelConfig& config,
      std::string common_ops_path,
      std::vector<int> devices,
      std::shared_ptr<NcclGroup> group,
      std::int64_t hc_count,
      std::int64_t hidden_size,
      std::int64_t hc_lowrank,
      double rms_norm_eps,
      QwenExpertQuantization quantization =
          QwenExpertQuantization::Fp8Block128,
      std::int64_t verify_width = 1, QwenWeightRegistries *weights = nullptr,
      std::string moe_runner_backend = {});
  ~QwenMoeSublayer();

  // `dp` (attention DP): the FFN boundary of an "ar" model. The mixed rows of
  // this shard are gathered over attention DP before the experts, and the
  // TP-summed output returns to this shard's rows before the combine.
  [[nodiscard]] QwenMoeSublayerOutput forward(
      const at::Tensor& branch_states, const QwenDpRows* dp = nullptr);
  [[nodiscard]] std::vector<at::Tensor> forward_ranks(
      const std::vector<at::Tensor>& branch_states, const QwenDpRows* dp = nullptr);
  // An empty attention-DP shard (an idle forward): the experts still run on the
  // gathered rows of its peers, with no local rows to combine.
  void forward_idle(const QwenDpRows& dp);
  // The stage's hyperconnection, for QwenHyperConnection::set_next_mix.
  [[nodiscard]] QwenHyperConnection& hyperconnection() noexcept {
    return *hyperconnection_;
  }

 private:
  // Shared expert on the main stream and router + routed experts on the
  // alternate stream over `operand` (this rank's or the gathered DP rows),
  // joined and gated: the block's TP-partial output.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> experts(const at::Tensor& operand);
  at::Device device_;
  std::shared_ptr<NcclGroup> group_;
  // The module-name prefix, for debug_tensor_dump.
  std::string dump_prefix_;
  std::int64_t hc_count_;
  std::int64_t hidden_size_;
  std::unique_ptr<QwenHyperConnection> hyperconnection_;
  std::unique_ptr<QwenExpertParallelMoe> routed_experts_;
  std::unique_ptr<QwenSharedExpert> shared_expert_;
  std::optional<c10::cuda::CUDAStream> alt_stream_;
  cudaEvent_t mixed_ready_event_ = nullptr;
  cudaEvent_t routed_done_event_ = nullptr;
};

}  // namespace qvac_grid
