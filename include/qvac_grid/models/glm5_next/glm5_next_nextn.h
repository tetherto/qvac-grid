#pragma once

#include "qvac_grid/models/glm5_next/glm5_next_config.h"
#include "qvac_grid/layers/norm/rms_norm.h"
#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/layers/linear/linear.h"
#include "qvac_grid/layers/moe/moe_gate.h"
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/models/glm5_next/glm5_next_attention.h"
#include "qvac_grid/layers/linear/dense_gated_mlp.h"
#include "qvac_grid/kernels/autotune_table.h"
#include <c10/cuda/CUDAStream.h>
#include <optional>

namespace qvac_grid {
// The NextN draft module's input/output boundaries.
// The draft decoder uses ordinary residual streams, not the target's mHC.
// Embedding/head sharing, attention metadata and graphs belong to the caller.
class Glm5NextNextNBoundary final {
 public:
  Glm5NextNextNBoundary(ModelWeights&, const Glm5NextConfig&,
      const PackageKernels&, const at::Device&, bool with_residual = false);
  at::Tensor fuse_inputs(const at::Tensor& embedding, const at::Tensor& previous_hidden) const;
  at::Tensor project_inputs(const at::Tensor& fused) const;
  at::Tensor prepare_inputs(const at::Tensor& embedding, const at::Tensor& previous_hidden) const;
  at::Tensor normalize_output(const at::Tensor& hidden) const;
  void normalize_output(at::Tensor& hidden, at::Tensor& residual) const;
 private:
  at::Tensor enorm_, hnorm_, eh_proj_;  // eh_proj: plain nn.Linear weight [H, 2H]
  double eps_;
  TVMFFISafeCallType fused_eh_norm_ = nullptr;
  const PackageKernels* kernels_ = nullptr;  // batch-invariant GEMMs only
  std::unique_ptr<RMSNorm> norm_;
};

// Draft construction resolves its own model fusion gate, independently of
// the target. Primitive replay tests may explicitly exercise fused storage.
struct Glm5NextNextNMoeBackends {
  std::string target = "marlin", draft = "marlin";
  bool enable_shared_expert_fusion = true;
  std::int64_t ep_size = 1;
};

// DeepseekV2MoE(is_nextn=True): ordinary BF16 experts (UnquantizedFusedMoEMethod
// under the draft runner), with the model-resolved fused shared slot or a
// separate BF16 shared expert on an alt stream.
// The model's TP collective remains outside this rank-local module.
class Glm5NextNextNMoE final {
 public:
  Glm5NextNextNMoE(ModelWeights&, const Glm5NextConfig&, PackageKernels&,
      const at::Device&, int64_t tp_rank, int64_t tp_size,
      Glm5NextNextNMoeBackends backends = {},
      std::optional<c10::cuda::CUDAStream> alt_stream = std::nullopt);
  StandardTopKOutput route(const at::Tensor&) const;
  at::Tensor forward(const at::Tensor&);
  std::int64_t num_fused_shared_experts() const { return fused_shared_; }
  void prepare_kernels(std::int64_t max_tokens) { experts_->prepare_kernels(max_tokens); }
 private:
  at::Tensor forward_normal_dual_stream(const at::Tensor&);
  std::optional<c10::cuda::CUDAStream> alt_stream_;
  std::int64_t fused_shared_ = 0;
  MoEGate gate_;
  std::unique_ptr<AutotuneTable> tuning_;
  std::unique_ptr<DenseGatedMlp> shared_experts_;
  std::unique_ptr<TopK> topk_;
  std::unique_ptr<FusedMoE> experts_;
};

struct Glm5NextNextNDecoderOutput { at::Tensor hidden, residual; };
class Glm5NextNextNDecoder final {
 public:
  using Branch = std::function<at::Tensor(const at::Tensor&)>;
  Glm5NextNextNDecoder(ModelWeights&, const Glm5NextConfig&, PackageKernels&,
      const at::Device&, int64_t tp_rank, int64_t tp_size,
      Branch attention, Branch reduce_attention, Branch reduce_ffn,
      Glm5NextNextNMoeBackends backends = {},
      std::optional<c10::cuda::CUDAStream> alt_stream = std::nullopt);
  void bind_stages(layer_boundary::LayerStack&, bool next_sparse, std::shared_ptr<NcclGroup> attn_tp);
  layer_boundary::LayerOutput forward(const at::Tensor&, ForwardBatch&);
  Glm5NextNextNDecoderOutput forward(const at::Tensor& projected);
  std::int64_t num_fused_shared_experts() const { return moe_.num_fused_shared_experts(); }
  void prepare_kernels(std::int64_t max_tokens) { moe_.prepare_kernels(max_tokens); }
 private:
  std::shared_ptr<layer_boundary::StageBoundary> attn_stage_, ffn_stage_;
  RMSNorm input_norm_, post_attention_norm_;
  Glm5NextNextNMoE moe_;
  Branch attention_, reduce_attention_, reduce_ffn_;
};

struct Glm5NextNextNOutput { at::Tensor hidden, topk_indices; };
// Draft module only: the worker shares target embeddings/head and owns the
// attention-backend metadata and graphs. All draft parameters enter the
// draft-only lazy loader.
class Glm5NextNextNModel final {
 public:
  Glm5NextNextNModel(ModelWeights&, const Glm5NextConfig&, PackageKernels&,
      const at::Device&, LinearParallelGroup, std::shared_ptr<DSATokenToKVPool>,
      std::shared_ptr<TopkV2Ops>, Glm5NextNextNDecoder::Branch reduce_attention,
      Glm5NextNextNDecoder::Branch reduce_ffn, Glm5NextNextNMoeBackends backends = {},
      const std::optional<DpAttentionLogitsContext>& dp = {});
  Glm5NextNextNModel(const Glm5NextNextNModel&) = delete;
  Glm5NextNextNModel& operator=(const Glm5NextNextNModel&) = delete;
  void bind_pool(std::shared_ptr<DSATokenToKVPool>);
  Glm5NextNextNOutput forward(const at::Tensor& embedding, const at::Tensor& previous_hidden,
      ForwardBatch&, const at::Tensor& carried_topk = {});
  std::int64_t num_fused_shared_experts() const { return decoder_.num_fused_shared_experts(); }
  // Compiles the routed experts' token-count specializations before serving.
  void prepare_kernels(std::int64_t max_tokens) { decoder_.prepare_kernels(max_tokens); }
 private:
  // One per draft module, used by the MoE's dual-stream shared expert during
  // capture.
  c10::cuda::CUDAStream alt_stream_;
  std::shared_ptr<DSATokenToKVPool> pool_;
  std::shared_ptr<TopkV2Ops> topk_;
  ForwardBatch* batch_ = nullptr;
  at::Tensor carried_topk_;
  bool dp_enabled_;
  Glm5NextNextNBoundary boundary_;
  Glm5NextAttention attention_;
  Glm5NextNextNDecoder decoder_;
};
}  // namespace qvac_grid
