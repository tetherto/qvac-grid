#pragma once

#include <memory>
#include <optional>
#include "qvac_grid/layers/moe/adaptive_expert_layout.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"

#include "qvac_grid/models/deepseek_v41/deepseek_v41_config.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_weight_loader.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/layers/vocab_parallel_embedding.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_vision.h"

namespace qvac_grid {
class SymmetricBarrier;

// Auto selects flashinfer_cutedsl for [32,32] ue8m0 FP8 weights when the
// package provides MXFP8 dense GEMM, otherwise DeepGEMM. Explicit backends
// pass through.
[[nodiscard]] std::string deepseek_v41_fp8_gemm_runner_backend(
    const json::Value& quantization_config, std::string_view requested,
    const PackageKernels& kernels);

// Target-only parameter graph of the DeepSeek V4 model with the V4.1
// configuration. Every projection is constructed before checkpoint dispatch.
// Meta-device construction permits a full-checkpoint shape audit without
// allocating weights or registering host memory. Attention data parallelism:
// with attention_tp set, the attention projections wq_b/wo_a/wo_b and the sink
// partition over that subgroup (parallel_group="attn_tp"), the embedding is
// replicated (enable_tp=not is_dp_attention_enabled()) and the LM head uses
// attention TP only with --enable-dp-lm-head. Experts, shared experts, the
// indexer and Engram keep the parent TP partition. Absent, every partition is
// parent TP.
struct DeepseekV41AttentionParallel {
  std::optional<LinearParallelGroup> attention_tp;
  bool enable_dp_lm_head = false;
  // --moe-runner-backend of the routed experts (for the DSpark draft the
  // resolved --speculative-moe-runner-backend): marlin or humming.
  std::string moe_runner_backend = "marlin";
  // --ep-size (moe_ep_size, dividing TP): routed experts split into EP
  // expert blocks over the TP group, each block's intermediate dimension over
  // its TP / EP ranks (DeepseekV41ExpertWeights); shared experts keep TP.
  std::int64_t moe_ep_size = 1;
  NcclGroup* expert_group = nullptr;
  // --moe-layout-prefill-switch-tokens: eager prefill rows that move the
  // adaptive expert layout (ExpertLayoutPrefillPolicy).
  std::int64_t expert_layout_prefill_switch_rows = 0;
};

class DeepseekV41Parameters {
 public:
  DeepseekV41Parameters(const json::Value& config, LinearParallelGroup tp,
                       at::Device device, const PackageKernels* kernels = nullptr,
                       bool dspark = false, EngramConfig engram = {},
                       NcclGroup* group = nullptr,
                       DeepseekV41AttentionParallel attention = {});
  // The partition the attention projections and sink use: the attention
  // subgroup under DP attention, otherwise parent TP.
  [[nodiscard]] const LinearParallelGroup& attention_tp() const { return attention_tp_; }
  [[nodiscard]] const std::string& moe_runner_backend() const { return moe_runner_backend_; }
  [[nodiscard]] std::int64_t moe_ep_size() const { return moe_ep_size_; }
  bool nvfp4_experts(std::int64_t layer) const;
  void load(TorchCheckpoint& checkpoint, DeepseekAotOps& ops);
  // Called before the normal loader/memory profile; every rank owns the same
  // replicated tower and modality-bias tensors, exactly once.
  void enable_vision(const PackageKernels* kernels = nullptr);
  [[nodiscard]] DeepseekV41VisionModel* vision() const { return vision_.get(); }
  [[nodiscard]] EngramEmbedding& engram(const std::string& name) const;
  // Collective, after load and before CUDA-graph capture: the Engram tables'
  // all_to_all lookups share one symmetric exchange sized for
  // `max_local_rows` tokens per rank (EngramEmbedding::use_symmetric_exchange).
  void use_engram_symmetric_exchange(std::int64_t max_local_rows, std::int64_t columns);
  [[nodiscard]] LinearBase& linear(const std::string& name) const;
  [[nodiscard]] const at::Tensor& tensor(const std::string& name) const;
  [[nodiscard]] const ModelWeights& bindings() const { return parameters_; }
  // FusedMoE's quant method consumes a layer's logical expert tensors and
  // its processed storage replaces them in process_weights_after_loading.
  [[nodiscard]] NcclGroup* expert_group() const { return expert_group_; }
  // The device barrier of adaptive expert layout switches over peer-mapped
  // slabs (ExpertLayoutStorage), shared by this model's layers; created at
  // the first call (collective). Null where the expert group cannot copy
  // between its ranks directly (symmetric_peer_copies_available).
  [[nodiscard]] std::shared_ptr<SymmetricBarrier> expert_barrier();
  // When an eager prefill moves the adaptive expert layout, shared by this
  // model's layers and its forward.
  [[nodiscard]] const std::shared_ptr<ExpertLayoutPrefillPolicy>& expert_layout_prefill_policy() const {
    return expert_layout_prefill_policy_;
  }
  [[nodiscard]] at::Tensor take(const std::string& name);
  void replace(const std::string& name, at::Tensor processed);
 private:
  json::Value config_;
  std::unique_ptr<Fp8Config> quant_;
  std::unique_ptr<ModelOptMixedPrecisionConfig> mixed_quant_;
  std::map<std::string, std::unique_ptr<LinearBase>> linears_;
  std::map<std::string, at::Tensor> tensors_;
  std::vector<std::unique_ptr<DeepseekV41ExpertWeights>> experts_;
  std::vector<std::unique_ptr<DeepseekV41EngramTable>> tables_;
  std::map<std::string, DeepseekV41ExpertLoader> expert_loaders_;
  ModelWeights parameters_;
  std::unique_ptr<DeepseekV41VisionModel> vision_;
  LinearParallelGroup attention_tp_;
  std::string moe_runner_backend_;
  std::int64_t moe_ep_size_{1};
  bool loaded_{false};
  bool dspark_{};
  NcclGroup* expert_group_ = nullptr;
  std::shared_ptr<SymmetricBarrier> expert_barrier_;
  std::shared_ptr<ExpertLayoutPrefillPolicy> expert_layout_prefill_policy_;
};
}  // namespace qvac_grid
