#pragma once
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>
#include <memory>
#include <string>

#include "qvac_grid/kernels/aot_ops.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen_router.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

// One process-local expert partition. The model joins the shared expert and
// owns the TP reduction on its main stream.
class QwenExpertParallelMoe final {
 public:
  QwenExpertParallelMoe(
      TorchCheckpoint& checkpoint, std::string layer_prefix,
      const QwenModelConfig& config, std::string common_ops_path,
      at::Device device, std::int64_t ep_rank, std::int64_t ep_size,
      QwenExpertQuantization quantization, std::int64_t verify_width,
      QwenWeightRegistries *weights = nullptr,
      std::string moe_runner_backend = {});

  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden_states);

 private:
  at::Device device_;
  std::unique_ptr<AotOps> router_ops_;
  std::unique_ptr<QwenRouter> router_;
  std::unique_ptr<FusedMoE> experts_;
  std::int64_t hidden_size_;
};

}  // namespace qvac_grid
