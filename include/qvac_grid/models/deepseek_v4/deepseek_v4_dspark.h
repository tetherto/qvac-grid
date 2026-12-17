#pragma once

#include "qvac_grid/layers/vocab_parallel_embedding.h"

#include "qvac_grid/models/deepseek_v4/deepseek_v4_decoder_layer.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace qvac_grid {

// DSpark uses the MQA attention with compression disabled and a draft-owned
// SWA cache: the same operator, with the DSpark constructor selected by
// DSparkV4Stage.
using DSparkAttention = DeepseekV4MqaAttention;

struct DSparkProposal {
  // [bs, gamma] draft token ids.
  at::Tensor draft_tokens;
  // [bs, gamma, vocab] step logits in the head's step dtype (fp32 for
  // DSparkV4MarkovHead), which the sampling accept reads.
  at::Tensor corrected_logits;
  at::Tensor draft_hidden;
};

// The Philox key of the draft noise and a device int64 counter that every
// draft block advances by one (graph replay, eager call and warm-up alike).
struct DSparkDraftNoise {
  std::int64_t key{};
  at::Tensor offset;  // int64 [1] on the device
};

// The server seed XORed with kDraftNoiseDomain so the draft noise differs
// from other samplers'.
[[nodiscard]] std::int64_t dspark_draft_noise_key(
    std::uint64_t random_seed) noexcept;

struct DSparkAcceptResult {
  std::int64_t accepted_draft_tokens{};
  std::int64_t commit_length{};
  std::int64_t bonus_token{};
  at::Tensor output_tokens;
};

// The draft query block is sized independently of the target verify window:
// `query_token_num = gamma if sample_from_anchor else gamma + 1`, while the
// verify window is always gamma + 1. `gamma` is
// DeepseekV4ModelConfig::dspark_block_size.
[[nodiscard]] std::int64_t dspark_draft_query_tokens(
    const DeepseekV4ModelConfig& config) noexcept;

// The runtime builds one verify-window metadata (block_size == gamma + 1) per
// batch and shares it between the draft and the target. The draft sees the
// verify window's positions/cache locations sliced to the first
// query_token_num columns per request. This function performs that slice:
// every per-token tensor keeps the first `query_tokens` rows of each
// request's block, per-request tensors are shared, and the per-forward
// FlashMLA schedule slots start empty.  Only
// device tensor ops are used, so it is safe inside CUDA graph capture.  When
// `query_tokens == verify_metadata.block_size` the result aliases the input.
[[nodiscard]] DSV4AttnMetadata dspark_draft_query_metadata(
    const DSV4AttnMetadata& verify_metadata, std::int64_t query_tokens);

// The DSpark hc head (fp32 RMS scale, F.linear mix, sigmoid pre weights,
// weighted stream sum) over the last stage's [tokens, hc_mult, hidden]
// residual, back in its dtype.
[[nodiscard]] at::Tensor dspark_hc_head(
    const at::Tensor& residual, const at::Tensor& hc_fn,
    const at::Tensor& hc_scale, const at::Tensor& hc_base, double norm_eps,
    double hc_eps);

// This rank's view of a TP-sharded Markov vocabulary:
// [vocab_start, vocab_start + vocab_size / world_size).
struct DSparkMarkovShard {
  std::int64_t vocab_size{};
  std::int64_t vocab_start{};
  std::int64_t rank{};
  std::int64_t world_size{1};
};

// DSparkV4MarkovHead.step_bias: the bf16 F.linear of the previous tokens'
// markov_w1 rows with this rank's markov_w2 vocabulary rows.
[[nodiscard]] at::Tensor dspark_markov_step_bias(
    const at::Tensor& markov_w1, const at::Tensor& local_markov_w2,
    const at::Tensor& previous_tokens);

// One Markov draft block (no greedy drafting, no sharded accept): per step,
// step_bias of the previous tokens, one MarkovSampleStep (bias add on the
// shard, vocabulary gather, token pick; rows at step temperature 0 take the
// fp32 argmax), the token broadcast from rank 0 (SpecTpSync site
// dspark-draft); then noise.offset += 1.
// `base_local_logits` is [bs * gamma, local vocab]; `logits_out`, when
// given, is a [bs, gamma, vocab] fp32 step-logits buffer (the draft graph's),
// else one is allocated.  Returns the [bs, gamma] tokens and the step logits.
[[nodiscard]] std::pair<at::Tensor, at::Tensor> dspark_draft_markov_block(
    const DeepseekAotOps& ops, const DSparkMarkovShard& shard,
    const std::function<at::Tensor(const at::Tensor&)>& step_bias,
    const at::Tensor& base_local_logits, std::int64_t gamma,
    const at::Tensor& anchor_tokens, const at::Tensor& step_temperatures,
    const DSparkDraftNoise& noise, at::Tensor logits_out,
    const DeepseekV4ForCausalLM::AllReduce& all_reduce,
    const DeepseekV4ForCausalLM::AllGather& all_gather);

class DSparkV4MarkovHead final {
 public:
  DSparkV4MarkovHead(const DeepseekV4Weights& weights,
                     const DeepseekV4ModelConfig& config,
                     DeepseekAotOps& ops,
                     std::int64_t tensor_parallel_rank,
                     std::int64_t tensor_parallel_size);

  [[nodiscard]] at::Tensor step_bias(const at::Tensor& previous_tokens) const;
  // dspark_draft_markov_block with this head's weights and shard.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> draft_markov_block(
      const at::Tensor& base_local_logits, const at::Tensor& anchor_tokens,
      const at::Tensor& step_temperatures, const DSparkDraftNoise& noise,
      at::Tensor logits_out,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      const DeepseekV4ForCausalLM::AllGather& all_gather) const;
  [[nodiscard]] at::Tensor previous_embeddings(
      const at::Tensor& token_ids) const;
  [[nodiscard]] std::int64_t vocab_size() const noexcept {
    return shard_.vocab_size;
  }

 private:
  const at::Tensor* w1_{};
  at::Tensor local_w2_;
  DeepseekAotOps* ops_{};
  DSparkMarkovShard shard_;
  std::int64_t gamma_{};
};

class DSparkV4Stage final {
 public:
  DSparkV4Stage(DeepseekV4Weights& weights,
                const DeepseekV4ModelConfig& config,
                DeepseekAotOps& ops,
                DeepGemmAot& deep_gemm,
                FlashMlaAot& flash_mla,
                std::int64_t stage_id,
                std::int64_t tensor_parallel_rank,
                std::int64_t tensor_parallel_size,
                at::Tensor shared_freqs = {});

  [[nodiscard]] at::Tensor forward_one(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const at::Tensor& positions,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce) const;
  [[nodiscard]] at::Tensor forward_block(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce) const;
  [[nodiscard]] at::Tensor forward_block(
      const at::Tensor& residual,
      const at::Tensor& input_ids,
      const DSV4AttnMetadata& metadata,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  // An IDLE shard's stage under attention DP: the MoE's DP gather only.
  void forward_idle(const DeepseekV4ForCausalLM::AllReduce& call) const;
  void inject_target_hidden(const at::Tensor& hidden,
                            const at::Tensor& positions) const;
  void inject_target_hidden(
      const at::Tensor& hidden, const at::Tensor& positions,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  void inject_target_hidden_graph(const at::Tensor& hidden,
                                   const at::Tensor& positions,
                                   const at::Tensor& commit_lens) const;
  void inject_target_hidden_graph(
      const at::Tensor& hidden, const DSV4AttnMetadata& metadata,
      const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  void inject_target_kv_graph(
      const at::Tensor& kv, const DSV4AttnMetadata& metadata,
      const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  void reserve_cache(std::int64_t max_total_tokens) const;
  void truncate_cache(std::int64_t sequence_length) const;
  void set_cache_length(std::int64_t sequence_length) const;
  [[nodiscard]] const at::Tensor& freqs_real() const noexcept;
  // stage.self_attn.wkv, which CommitKvProj stacks.
  [[nodiscard]] const ReplicatedLinear& wkv() const {
    return layer_->self_attn().wkv();
  }

 private:
  std::unique_ptr<DeepseekV4DecoderLayer> layer_;
};

class DeepseekV4ForCausalLMDSpark final {
 public:
  DeepseekV4ForCausalLMDSpark(
      DeepseekV4Weights& weights,
      const DeepseekV4ModelConfig& config,
      DeepseekAotOps& ops,
      DeepGemmAot& deep_gemm,
      FlashMlaAot& flash_mla,
      std::int64_t tensor_parallel_rank,
      std::int64_t tensor_parallel_size,
      std::uint64_t random_seed);

  // The draft noise.  The offset is part of the draft graphs' captured
  // state; callers that run the proposal outside serving (graph warm-up)
  // save and restore it, and the worker sets the offset serving starts from
  // (set_draft_noise_offset) once its graphs are recorded.
  [[nodiscard]] const DSparkDraftNoise& draft_noise() const noexcept {
    return noise_;
  }
  void set_draft_noise_offset(std::int64_t offset) const;
  // One [max_bs, gamma, vocab] buffer the draft graphs of every batch bucket
  // write their step logits into, allocated once before the first capture.
  void reserve_graph_step_logits(std::int64_t max_batch_size);
  [[nodiscard]] at::Tensor graph_step_logits(std::int64_t batch_size) const;

  void reserve_cache(std::int64_t max_total_tokens) const;
  void inject_target_hidden(const at::Tensor& target_hidden,
                            const at::Tensor& positions) const;
  void inject_target_hidden(
      const at::Tensor& target_hidden, const at::Tensor& positions,
      DeepseekV4TokenToKvPool& cache,
      const DeepseekV4RequestAllocation& request) const;
  void inject_target_hidden_graph(const at::Tensor& target_hidden,
                                   const at::Tensor& positions,
                                   const at::Tensor& commit_lens) const;
  void inject_target_hidden_graph(
      const at::Tensor& target_hidden, const DSV4AttnMetadata& metadata,
      const at::Tensor& commit_lens, DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests) const;
  void truncate_cache(std::int64_t sequence_length) const;
  void set_cache_length(std::int64_t sequence_length) const;
  // Every proposal runs draft_markov_block; the greedy ones at step
  // temperature 0.  `logits_out` is the graph's step-logits buffer
  // (graph_step_logits), undefined on the eager path.
  [[nodiscard]] DSparkProposal propose_greedy(
      const at::Tensor& anchor_token,
      std::int64_t prefix_length,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      const DeepseekV4ForCausalLM::AllGather& all_gather,
      const at::Tensor& logits_out = {}) const;
  [[nodiscard]] DSparkProposal propose_greedy_block(
      const at::Tensor& anchor_token,
      std::int64_t prefix_length,
      const DSV4AttnMetadata& metadata,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      const DeepseekV4ForCausalLM::AllGather& all_gather,
      const at::Tensor& logits_out = {}) const;
  [[nodiscard]] DSparkProposal propose_greedy_block(
      const at::Tensor& anchor_tokens,
      const DSV4AttnMetadata& metadata,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      const DeepseekV4ForCausalLM::AllGather& all_gather,
      const at::Tensor& logits_out = {}) const;
  // resolve_draft_params: step temperature 0 on greedy_mask rows, else
  // clamp(temperature, 1e-5).
  [[nodiscard]] DSparkProposal propose_sampled_block(
      const at::Tensor& anchor_tokens, const DSV4AttnMetadata& metadata,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const at::Tensor& temperatures, const at::Tensor& greedy_mask,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      const DeepseekV4ForCausalLM::AllGather& all_gather,
      const at::Tensor& logits_out = {}) const;
  [[nodiscard]] at::Tensor confidence(
      const at::Tensor& draft_hidden,
      const at::Tensor& previous_tokens) const;
  // DSparkWorkerV2's draft forward: the local (TP-sharded) base logits of
  // every query row of the `ids` blocks ([bs * query_tokens, local vocab]),
  // from the target verify-window `metadata`; the shared worker runs the
  // Markov steps (draft_markov_block) over them.
  [[nodiscard]] at::Tensor base_logits(
      const at::Tensor& ids, const DSV4AttnMetadata& metadata,
      DeepseekV4TokenToKvPool& cache,
      const std::vector<DeepseekV4RequestAllocation>& requests,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce) const;
  // DSparkV4MarkovHead.step_bias.
  [[nodiscard]] at::Tensor step_bias(const at::Tensor& previous_tokens) const;
  // run_idle_participation's IDLE draft forward under attention DP: every
  // stage's MoE joins the peers' DP gather with no local rows.
  void forward_idle(const DeepseekV4ForCausalLM::AllReduce& call) const;

 private:
  [[nodiscard]] at::Tensor embed(
      const at::Tensor& input_ids,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce) const;
  // [anchor, noise x (query_tokens - 1)] per request, flattened.
  [[nodiscard]] at::Tensor draft_block_ids(
      const at::Tensor& anchor_tokens, std::int64_t batch_size) const;
  // Rows fed to the head: all query rows when sampling from the anchor,
  // otherwise the anchor row is dropped.
  [[nodiscard]] at::Tensor select_draft_hidden(
      const at::Tensor& residual, std::int64_t batch_size) const;
  [[nodiscard]] at::Tensor collapse_hc(const at::Tensor& residual) const;
  // The pooled draft block's attention metadata: its rows of the verify
  // window, with the DSpark SWA keys (the context window before the
  // block, then the whole block) built into `storage`.
  [[nodiscard]] const DSV4AttnMetadata& draft_attention_metadata(
      const DSV4AttnMetadata& verify_metadata, DeepseekV4TokenToKvPool& cache,
      DSV4AttnMetadata& storage) const;
  [[nodiscard]] at::Tensor rms_norm(
      const at::Tensor& input, const at::Tensor& weight) const;
  [[nodiscard]] at::Tensor project_commit_kv(
      const at::Tensor& input) const;
  // collapse_hc_head -> final norm -> local lm_head logits -> Markov block.
  [[nodiscard]] DSparkProposal propose_from_hidden(
      const at::Tensor& residual, const at::Tensor& anchor_tokens,
      std::int64_t batch_size, const at::Tensor& step_temperatures,
      const at::Tensor& logits_out,
      const DeepseekV4ForCausalLM::AllReduce& all_reduce,
      const DeepseekV4ForCausalLM::AllGather& all_gather) const;

  const DeepseekV4ModelConfig* config_{};
  DeepseekAotOps* ops_{};
  DeepGemmAot* deep_gemm_{};
  std::int64_t rank_{};
  std::int64_t world_size_{};
  bool dp_attention_{};
  std::unique_ptr<VocabParallelEmbedding> embedding_;
  std::unique_ptr<ParallelLMHead> lm_head_;
  const at::Tensor* hc_head_fn_{};
  const at::Tensor* hc_head_base_{};
  const at::Tensor* hc_head_scale_{};
  const at::Tensor* final_norm_{};
  const at::Tensor* confidence_weight_{};
  // stage 0's main_proj.
  std::unique_ptr<ReplicatedLinear> main_projection_;
  at::Tensor main_norm_;
  // CommitKvProj's _StackedWkvWeight: the stages' wkv weights (and block
  // scales) stacked once, run through stage 0's wkv quant method.
  at::Tensor commit_wkv_weight_;
  at::Tensor commit_wkv_scale_;
  std::int64_t commit_kv_width_{};
  std::vector<std::unique_ptr<DSparkV4Stage>> stages_;
  std::unique_ptr<DSparkV4MarkovHead> markov_;
  DSparkDraftNoise noise_;
  at::Tensor graph_step_logits_;
  // The draft pool's swa_valid_from (one int64 per request slot, zero).
  mutable at::Tensor swa_valid_from_;
};

// Greedy acceptance is deliberately isolated from model execution so the
// same semantics are used by eager, graph, and unit-test paths.
[[nodiscard]] DSparkAcceptResult dspark_accept_greedy(
    const at::Tensor& candidates,
    const at::Tensor& target_logits,
    std::int64_t max_commit_tokens = -1);
[[nodiscard]] DSparkAcceptResult dspark_accept_sampling(
    const at::Tensor& candidates,
    const at::Tensor& target_logits,
    const at::Tensor& draft_logits,
    double temperature,
    const at::Tensor& uniforms,
    std::int64_t max_commit_tokens = -1);

}  // namespace qvac_grid
