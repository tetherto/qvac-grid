#pragma once
#include "qvac_grid/models/deepseek_v41/deepseek_v41_dspark_config.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_decoder_layer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_sparse_attention.h"
#include "qvac_grid/model_executor/executable_model.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_kv_pool.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_attn_backend.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_boundary.h"
#include "qvac_grid/speculative/dspark_phase_input.h"
#include <optional>
namespace qvac_grid {
struct DeepseekV41DSparkInput final : DSparkPhaseInput {
  at::Tensor swa_locations, swa_indices, swa_lengths;
};
// DSparkV4ForCausalLM's V4.1 configuration. The shared draft ModelRunner owns
// this complete executable and its weights/cache; vocabulary modules are views
// of the target, and request placement remains scheduler-owned.
class DeepseekV41DSparkModel final : public ExecutableModel {
 public:
  using Reduce=std::function<void(at::Tensor&)>;
  DeepseekV41DSparkModel(json::Value config,std::filesystem::path checkpoint,
      const PackageKernels& kernels,DeepseekAotOps& ops,FlashMlaAot& flash,
      LinearParallelGroup tp,Reduce reduce,at::Tensor freqs,
      std::int64_t gamma_override=0,DeepseekV41AttentionParallel attention={});
  // Target layout under attention DP: attention on attention TP, the stages'
  // MoE behind the target's DP gather (an idle shard forwards IDLE).
  void set_dp_attention(DeepseekV4DpAttention dp);
  std::string_view architecture() const noexcept override {return "DeepseekV4ForCausalLMDSpark";}
  std::int64_t vocab_size() const noexcept override {return config_.at("vocab_size").integer();}
  void load_weights() override;
  void bind_shared_vocabulary(LinearBase& embedding,ParallelLMHead& head);
  void bind_cache(DeepseekV41PoolOptions options,DeepseekV41PoolSizes sizes,at::Device device);
  // The draft pool's device infos: each stage's SWA buffer, addressed by the
  // target SWA indices.
  std::vector<DevicePoolInfo> get_device_pool_infos() const;
  ModelRunnerOutput forward(ForwardBatch& batch,std::int64_t splits=1) override;
  at::Tensor project_target_hidden(const at::Tensor& target_hidden);
  void inject(const at::Tensor& target_hidden,const at::Tensor& locations,const at::Tensor& positions);
  at::Tensor step_bias(const at::Tensor& previous);
  const DeepseekV41DSparkConfig& draft_config() const {return draft_;}
 private:
  DeepseekV4AttnBackend attention_backend_;
  json::Value config_,stage_config_;
  DeepseekV41DSparkConfig draft_;
  std::filesystem::path checkpoint_;
  const PackageKernels* kernels_;
  DeepseekAotOps* ops_;
  FlashMlaAot* flash_;
  LinearParallelGroup tp_;
  DeepseekV41AttentionParallel attention_;
  std::optional<DeepseekV4DpAttention> dp_;
  Reduce reduce_;
  at::Tensor freqs_;
  std::unique_ptr<DeepseekV41Parameters> parameters_;
  std::vector<at::Tensor> swa_;
  std::int64_t page_{};
  std::vector<std::unique_ptr<DeepseekV41MqaProjections>> projections_;
  std::vector<std::unique_ptr<DeepseekV41DecoderLayer>> stages_;
  DeepseekV41DraftAttentionStreamPolicy attention_stream_policy_;
  std::optional<c10::cuda::CUDAStream> attention_kv_stream_;
  LinearBase* embedding_{};
  ParallelLMHead* head_{};
};
}
