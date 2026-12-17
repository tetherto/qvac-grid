#pragma once

#include "qvac_grid/models/deepseek_v4/deepseek_v4_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_boundary.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_hyperconnection.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_moe.h"

#include <ATen/ATen.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace qvac_grid {

struct DeepseekV4DeferredMhcState {
  at::Tensor hidden_states;
  at::Tensor residual;
  at::Tensor post;
  at::Tensor combine;
};

// One rank-local DeepSeek-V4 decoder layer. Collective ownership stays with
// the worker/model runner: the model layer is kept separate from its
// tensor-parallel process group.
class DeepseekV4DecoderLayer final {
 public:
  // The layer's collectives: the layer call with its attention (ATTN_TP sum)
  // and MoE (DP gather, MOE_OUTPUT sum, row return) transports. Callers with
  // a plain TP all-reduce get the attention-DP-1 plan.
  using AllReduce = DeepseekV4LayerCall;

  DeepseekV4DecoderLayer(
      DeepseekV4Weights& weights,
      const DeepseekV4ModelConfig& config,
      DeepseekAotOps& ops,
      DeepGemmAot& deep_gemm,
      FlashMlaAot& flash_mla,
      std::int64_t layer_id,
      std::int64_t tensor_parallel_rank,
      std::int64_t tensor_parallel_size,
      at::Tensor shared_freqs = {});
  ~DeepseekV4DecoderLayer();
  DeepseekV4DecoderLayer(
      DeepseekV4Weights& weights,
      const DeepseekV4ModelConfig& config,
      DeepseekAotOps& ops,
      DeepGemmAot& deep_gemm,
      FlashMlaAot& flash_mla,
      std::string parameter_prefix,
      std::int64_t cache_layer_id,
      std::int64_t tensor_parallel_rank,
      std::int64_t tensor_parallel_size,
      bool boundary_mhc_fusions,
      at::Tensor shared_freqs = {});

  // With deferred state, retain the FFN update for the next layer's fused
  // attention read. Materialize with complete_deferred_mhc at capture/head.
  [[nodiscard]] at::Tensor forward_prefill(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4DeferredMhcState* deferred = nullptr) const;
  [[nodiscard]] at::Tensor forward_prefill(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request,
      const DSV4PrefillMetadata& metadata,
      DeepseekV4DeferredMhcState* deferred = nullptr) const;
  [[nodiscard]] at::Tensor forward_decode(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4DeferredMhcState* deferred = nullptr) const;
  [[nodiscard]] at::Tensor forward_decode(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request,
      DeepseekV4DeferredMhcState* deferred = nullptr) const;
  [[nodiscard]] at::Tensor forward_mixed(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4MixedRow>& rows,
      DeepseekV4DeferredMhcState* deferred = nullptr) const;
  // Breakable prefill graph: the layer on the bucket's rows, its attention
  // through DeepseekV4MqaAttention::forward_prefill_graph on `live`.
  [[nodiscard]] at::Tensor forward_prefill_graph(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      const DeepseekV4PrefillGraphLive& live,
      DeepseekV4DeferredMhcState* deferred = nullptr) const;
  [[nodiscard]] at::Tensor forward_verify(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  [[nodiscard]] DeepseekV4DeferredMhcState forward_verify_deferred(
      const at::Tensor& residual,
      const DeepseekV4DeferredMhcState* previous,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  [[nodiscard]] DeepseekV4DeferredMhcState forward_verify_deferred(
      const at::Tensor& residual,
      const DeepseekV4DeferredMhcState* previous,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  [[nodiscard]] at::Tensor complete_deferred_mhc(
      const DeepseekV4DeferredMhcState& state) const;
  [[nodiscard]] at::Tensor forward_dspark_block(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce) const;
  [[nodiscard]] at::Tensor forward_dspark_block(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  // An empty attention-DP shard's layer: only the MoE row transport and the
  // experts over the gathered rows.
  void forward_idle(const AllReduce& call) const;
  void reserve_single_request_cache(std::int64_t max_total_tokens) const;
  // The layer half of the mHC kernel prewarm: the attention hyperconnection's
  // prenorm (with this layer's input norm) for every split count over
  // [1, max_num_tokens], then a one-token mhc_post. Returns the number of
  // prenorm buckets.
  std::size_t prewarm_mhc_kernels(std::int64_t max_num_tokens) const;
  // The mHC size classes of an extend over [1, max_num_tokens]
  // (mhc_size_class_boundaries), for the prefill graph buckets.
  [[nodiscard]] std::vector<std::int64_t> prefill_size_class_boundaries(
      std::int64_t max_num_tokens) const;
  void inject_target_hidden(const at::Tensor& input,
                            const at::Tensor& positions) const;
  void inject_target_hidden_graph(const at::Tensor& input,
                                   const at::Tensor& positions,
                                   const at::Tensor& commit_lens) const;
  void inject_target_hidden(
      const at::Tensor& input, const at::Tensor& positions,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  void inject_target_hidden_graph(
      const at::Tensor& input, const DSV4AttnMetadata& metadata,
      const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  void inject_target_kv_graph(
      const at::Tensor& kv, const DSV4AttnMetadata& metadata,
      const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  void truncate_single_request_cache(std::int64_t sequence_length) const;
  void set_single_request_cache_length(std::int64_t sequence_length) const;
  [[nodiscard]] const at::Tensor& freqs_real() const noexcept {
    return attention_.freqs_real();
  }
  [[nodiscard]] const DeepseekV4MqaAttention& self_attn() const noexcept {
    return attention_;
  }

 private:
  // The EXTEND layer body around one attention call (pooled prefill, packed
  // mixed rows and the breakable prefill graph).
  [[nodiscard]] at::Tensor forward_extend(
      const at::Tensor& residual, const at::Tensor& input_ids,
      const at::Tensor& positions, const AllReduce& all_reduce,
      DeepseekV4DeferredMhcState* deferred,
      const std::function<at::Tensor(const at::Tensor&)>& attention) const;
  // The attention read of the layer boundary: the fused mHC pre + RMSNorm,
  // or with boundary_mhc_fusions off hc_pre(norm=None) then RMSNorm.
  [[nodiscard]] DeepseekV4HyperPreOutput attention_read(
      const at::Tensor& residual) const;
  [[nodiscard]] DeepseekV4HyperBoundaryOutput prepare_ffn(
      const at::Tensor& attention_output,
      const at::Tensor& residual,
      const DeepseekV4HyperPreOutput& attention_pre) const;
  // padding_rows: DeepseekV4MoeTransport::padding_rows (undefined: none).
  [[nodiscard]] at::Tensor forward_moe(
      const at::Tensor& hidden_states,
      const at::Tensor& input_ids,
      const at::Tensor& padding_rows = {}) const;

  std::string dump_prefix_;
  const DeepseekV4ModelConfig* config_{};
  // Boundary mHC fusions: off for the DSpark draft stages, which read each
  // boundary unfused.
  bool boundary_mhc_fusions_{true};
  DeepseekV4Hyperconnection attention_hc_;
  DeepseekV4Hyperconnection ffn_hc_;
  DeepseekV4MqaAttention attention_;
  DeepseekV2MoE moe_;
  at::Tensor input_norm_;
  at::Tensor post_attention_norm_;
  int device_index_{-1};
  cudaEvent_t moe_input_ready_{nullptr};
  cudaEvent_t shared_expert_done_{nullptr};
};

}  // namespace qvac_grid
