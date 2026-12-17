#pragma once

#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include "qvac_grid/models/deepseek_v4/deepseek_v4_decoder_layer.h"
#include "qvac_grid/layers/logits_processor.h"
#include "qvac_grid/distributed/multimem_all_gather.h"

#include <ATen/ATen.h>

#include <cstddef>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace qvac_grid {

struct LogitsMetadata;

struct DeepseekV4ModelOutput {
  at::Tensor hidden_states;
  at::Tensor pre_hc_head;
  at::Tensor dspark_target_hidden;
};

// Rank-local DeepSeek V4 model and its causal-LM head. Communication is
// supplied by ModelRunner so model math does not own a process group or
// scheduler state.
class DeepseekV4ForCausalLM final {
 public:
  using AllReduce = DeepseekV4DecoderLayer::AllReduce;
  using AllGather = std::function<at::Tensor(const at::Tensor&)>;

  DeepseekV4ForCausalLM(
      DeepseekV4Weights& weights,
      const DeepseekV4ModelConfig& config,
      DeepseekAotOps& ops,
      DeepGemmAot& deep_gemm,
      FlashMlaAot& flash_mla,
      std::int64_t tensor_parallel_rank,
      std::int64_t tensor_parallel_size,
      std::int64_t layer_limit = 0,
      bool capture_dspark_hidden = false);

  [[nodiscard]] DeepseekV4ModelOutput forward_prefill(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_prefill(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_decode(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_decode(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_decode(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_mixed(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const std::vector<std::int64_t>& row_lengths,
      std::size_t num_prefill_reqs) const;
  // Host planning of an EXTEND forward: the requests' cache extents (reserve
  // and commit) and the forward's compressor plans and store locations.
  // forward_prefill / forward_mixed run these; the breakable prefill graph
  // runs them before its replay.
  [[nodiscard]] DSV4PrefillMetadata plan_prefill(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  [[nodiscard]] std::vector<DeepseekV4MixedRow> plan_mixed(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const std::vector<std::int64_t>& row_lengths,
      std::size_t num_prefill_reqs) const;
  // The breakable prefill graph's body on a bucket's rows (live rows first,
  // padding rows token 0 at position 0); attention cores run on `live`.
  [[nodiscard]] DeepseekV4ModelOutput forward_prefill_graph(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      const DeepseekV4PrefillGraphLive& live) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_target_verify(
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  [[nodiscard]] DeepseekV4ModelOutput forward_target_verify(
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  void reserve_single_request_cache(std::int64_t max_total_tokens) const;
  // Run once at load before any forward: the first decoder layer's mHC
  // kernels for every prenorm split count over [1, max_num_tokens] (the worker
  // passes the scheduler's chunked_prefill_size). Returns the number of
  // prenorm buckets.
  std::size_t prewarm_mhc_kernels(std::int64_t max_num_tokens) const;
  // Token counts where an extend's kernels change configuration (every
  // layer's mHC size classes, CudaGraphInit::Prefill::size_class_boundaries).
  [[nodiscard]] std::vector<std::int64_t> prefill_size_class_boundaries(
      std::int64_t max_num_tokens) const;
  // --mem-fraction-static, which bounds the prefill indexer's MQA-logits
  // scratch (mqa_logits_utils); unset budgets 30 % of the device.
  void set_mem_fraction_static(std::optional<double> fraction) noexcept {
    mem_fraction_static_ = fraction;
  }

  // The LogitsProcessor's logits gatherer: the vocab-parallel logits gather
  // (the multimem all-gather, NCCL past its guards). Unset, logits() uses
  // the all_gather it is passed.
  void set_logits_gatherer(std::shared_ptr<MultimemAllGatherer> gatherer) noexcept {
    logits_gatherer_ = std::move(gatherer);
  }
  // LogitsProcessor(enable_dp_attention) over the worker's TP and attention
  // TP groups; set only when the weights partition attention for DP.
  void set_dp_attention_logits(DpAttentionLogitsContext context, bool enable_dp_lm_head) {
    if (!dp_attention_) throw std::logic_error("DeepSeek DP logits without attention-DP weights");
    dp_logits_ = std::move(context);
    enable_dp_lm_head_ = enable_dp_lm_head;
  }
  [[nodiscard]] bool dp_attention() const noexcept { return dp_attention_; }

  // An empty attention-DP shard: every layer's MoE transport (gather, the
  // TP-sharded experts over the gathered rows, sum and row return): an idle
  // shard still enters each layer boundary's collectives.
  void forward_idle(const AllReduce& call) const;
  [[nodiscard]] std::int64_t hidden_size() const noexcept { return config_->hidden_size; }
  [[nodiscard]] at::TensorOptions hidden_options() const {
    return lm_head_->param("weight").data.options();
  }

  [[nodiscard]] at::Tensor logits(
      const at::Tensor& hidden_states,
      const AllGather& all_gather,
      const LogitsMetadata* metadata = nullptr) const;

  [[nodiscard]] at::Tensor forward_prefill_logits(
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const AllReduce& all_reduce,
      const AllGather& all_gather) const;

 private:
  [[nodiscard]] at::Tensor embed(
      const at::Tensor& input_ids, const AllReduce& all_reduce) const;
  [[nodiscard]] at::Tensor hc_head(const at::Tensor& residual) const;
  [[nodiscard]] at::Tensor rms_norm(
      const at::Tensor& input, const at::Tensor& weight) const;

  const DeepseekV4ModelConfig* config_{};
  DeepseekAotOps* ops_{};
  std::int64_t rank_{};
  std::int64_t world_size_{};
  bool capture_dspark_hidden_{};
  bool dp_attention_{};
  bool enable_dp_lm_head_{};
  std::optional<DpAttentionLogitsContext> dp_logits_;
  std::optional<double> mem_fraction_static_;
  std::shared_ptr<MultimemAllGatherer> logits_gatherer_;
  std::unique_ptr<VocabParallelEmbedding> embedding_;
  const at::Tensor* final_norm_{};
  const at::Tensor* hc_head_fn_{};
  const at::Tensor* hc_head_base_{};
  const at::Tensor* hc_head_scale_{};
  std::unique_ptr<ParallelLMHead> lm_head_;
  std::vector<std::unique_ptr<DeepseekV4DecoderLayer>> layers_;
};

}  // namespace qvac_grid
