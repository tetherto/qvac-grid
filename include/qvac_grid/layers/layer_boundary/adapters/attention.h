#pragma once

#include "qvac_grid/model_executor/forward_context.h"
#include "qvac_grid/layers/layer_boundary/prepare.h"

namespace qvac_grid::layer_boundary {
struct FactoryConfig;
using QkvLatent = std::function<at::Tensor(ComputeInput, ForwardBatch&)>;
using AttentionInputAdapter = std::function<ComputeInput(ComputeInput, ForwardBatch&, const QkvLatent&)>;
using TpGather = std::function<at::Tensor(at::Tensor, ForwardBatch&)>;

// Only ForwardContext owns this mutable invocation; neither a worker nor a
// StagePlan retains batch tensors.
class AttentionInputs {
 public:
  AttentionInputs(ComputeInput, ForwardBatch&, QkvLatent, TpGather,
                  bool is_pre_gathered = false);
  at::Tensor fetch_qkv_latent();
 private:
  ComputeInput hidden_states_local_;
  ForwardBatch& batch_;
  QkvLatent qkv_latent_func_;
  TpGather gather_;
  at::Tensor qkv_latent_;
  bool is_pre_gathered_;
};

// Construction-time facts supplied by the model/backend, not server knobs.
struct AttentionContextConfig {
  std::optional<int> q_lora_rank;
  bool is_dsa = false, is_mhc = false;
  bool accelerator = false, piecewise_prefill = false, eagle3 = false;
};
class AttnTpContext {
 public:
  AttnTpContext(const FactoryConfig&, AttentionContextConfig);
  bool allow_input_scattered() const { return allow_input_scattered_; }
  bool is_dsa() const { return is_dsa_; }
  bool use_input_scattered(const ForwardBatch&) const;
  static bool input_scattered();
  static void set_attn_inputs(std::shared_ptr<AttentionInputs>);
  static at::Tensor fetch_qkv_latent();
  static void clear_attn_inputs();
 private:
  bool allow_input_scattered_, is_dsa_;
};

// Clears inputs on both normal and exceptional exit; restores the enclosing
// flag, without restoring an enclosing cached input.
class AttentionInputScope final {
 public:
  AttentionInputScope(const AttnTpContext&, const ForwardBatch&);
  ~AttentionInputScope();
  AttentionInputScope(const AttentionInputScope&) = delete;
  AttentionInputScope& operator=(const AttentionInputScope&) = delete;
 private:
  ForwardContext& context_;
  ForwardFlagScope flag_;
};
ComputeInput attn_input_default(ComputeInput, ForwardBatch&, QkvLatent, TpGather);
ComputeInput attn_input_scattered(ComputeInput, ForwardBatch&, QkvLatent,
                                TpGather, const AttnTpContext&);
// Gathers over the parent TP group with the input_ids length, not over
// attention TP.
at::Tensor tp_gather(at::Tensor, ForwardBatch&, NcclGroup&);
}  // namespace qvac_grid::layer_boundary
