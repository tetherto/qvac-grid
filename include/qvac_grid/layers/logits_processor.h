#pragma once

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/input_logprob_processor.h"
#include "qvac_grid/layers/aux_hidden_states.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

namespace qvac_grid {

class DpRowTransport;
class MultimemAllGatherer;
class NcclGroup;
class PackageKernels;

struct LogitsProcessorOutput {
  at::Tensor next_token_logits;
  at::Tensor input_token_logits;
  std::vector<std::vector<float>> input_token_logprobs;
  std::vector<std::vector<std::vector<std::pair<std::uint32_t, float>>>> input_top_logprobs;
  at::Tensor hidden_states;
  at::Tensor hidden_states_token_indices;
  // compute_spec_logprobs: acceptance-compacted, device-resident output rows.
  at::Tensor next_token_logprobs;
  at::Tensor next_token_top_logprobs_val, next_token_top_logprobs_idx;

  // Assemble row partitions produced by native split forwards. A single
  // partition keeps its storage, as an ordinary forward returns its output
  // directly, instead of allocating and copying it with cat.
  // The result owns its storage and is contiguous, including for row views.
  [[nodiscard]] static at::Tensor concatenate_rows(
      const std::vector<at::Tensor>& partitions);
};

// Per-batch metadata of the logits processor.
struct LogitsMetadata {
  ForwardMode forward_mode = ForwardMode::IDLE;
  CaptureHiddenMode capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
  bool extend_return_logprob = false;
  at::Tensor extend_seq_lens;
  // Explicit selections used by native speculative/graph callers.
  at::Tensor select_index;
  std::vector<InputLogprobRow> input_logprob_rows;
  std::optional<std::vector<std::int64_t>> global_num_tokens_for_logprob_cpu;
  at::Tensor global_num_tokens_for_logprob_gpu;
  std::int64_t global_dp_buffer_len = 0;
  // GraphSharedOutput rows: the FP32 logits are written here when the shapes
  // match (graph captures then share one output across shapes).
  at::Tensor next_token_logits_buffer;
  bool padded_idle_prefill = false;
  // This view owns logits offsets, not the attention forward's padded offsets.
  [[nodiscard]] ForwardBatch compute_dp_attention_metadata(const DpAttentionConfig&) const;
  static LogitsMetadata from_forward_batch(const ForwardBatch& batch);
};

struct DpAttentionLogitsContext {
  DpAttentionConfig config;
  std::shared_ptr<NcclGroup> tp_group, attn_tp_group;
  // The worker's DpRowTransport over tp_group for the MoE row gather and
  // return (null: NCCL). The logits path does not use it.
  std::shared_ptr<DpRowTransport> row_transport;
  // The rows one shard gathers at most through it (its decode/verify rows).
  std::int64_t row_transport_rows = 0;
};

struct LogitsProcessorConfig {
  std::int64_t vocab_size;
  std::optional<double> final_logit_softcapping;
  std::optional<double> logit_scale;
  bool enable_dp_attention = false;
  bool enable_multi_item_scoring = false;
  bool return_full_logits = false;
  bool enable_dp_lm_head = false;
};

class LogitsProcessor final {
 public:
  // Each callback invokes its rank's ParallelLMHead::logits (quant_method.apply),
  // under the caller's device guard. Native NcclGroup gathers all rank tensors
  // in one call.
  using LMHead = std::function<at::Tensor(const at::Tensor&)>;
  using LMHeads = std::vector<LMHead>;
  // Caller supplies its existing packaged FP32-copy kernel when required.
  using CopyLogits = std::function<at::Tensor(const at::Tensor&)>;
  using Gather = std::function<at::Tensor(const std::vector<at::Tensor>&)>;
  explicit LogitsProcessor(LogitsProcessorConfig config,
                           const PackageKernels* kernels = nullptr,
                           std::int64_t chunk_size = 2048,
                           std::optional<DpAttentionLogitsContext> dp_attention = std::nullopt);
  [[nodiscard]] LogitsProcessorOutput forward(const at::Tensor& hidden_states,
      const LogitsMetadata& metadata, const LMHeads& lm_heads, const Gather& gather = {},
      const AuxHiddenStates& aux_hidden_states = at::Tensor{}) const;
  [[nodiscard]] at::Tensor _get_logits(const at::Tensor& hidden_states,
      const LMHeads& lm_heads, const Gather& gather = {},
      const CopyLogits& copy_logits = {}, const LogitsMetadata* metadata = nullptr) const;
  // Models with a final mixer/norm may select rows after that stage. Keep
  // selection on the device using ForwardBatch's existing extend lengths.
  [[nodiscard]] at::Tensor _get_pruned_states(const at::Tensor& hidden_states,
      const LogitsMetadata& metadata) const;
 private:
  LogitsProcessorConfig config_;
  const PackageKernels* kernels_;
  InputLogprobProcessor input_logprob_processor_;
  std::optional<DpAttentionLogitsContext> dp_attention_;
  [[nodiscard]] bool gather_dp_hidden_states() const;
  [[nodiscard]] at::Tensor _gather_attn_tp_logits(const at::Tensor&) const;
};

// The LogitsProcessor's logits gatherer: the multimem all-gather
// (MultimemAllGatherer) of the vocab-parallel logits, enabled at TP > 1,
// entry barrier skipped, sized by recommended_max_tokens(include_prefill=False,
// floor=128) from the schedule and speculative server arguments read at model
// construction (an unset --max-running-requests counts as 0). Null without a
// process-rank group of at least two ranks: world size 1 gathers nothing,
// and the single-process layouts gather with NCCL. The gatherer returns a view
// of its symmetric buffer that the next gather overwrites, so callers consume
// it before they gather again.
[[nodiscard]] std::shared_ptr<MultimemAllGatherer> make_logits_gatherer(
    std::shared_ptr<NcclGroup> group, const PackageKernels& kernels,
    std::int64_t max_running_requests, std::int64_t speculative_num_draft_tokens,
    std::int64_t speculative_eagle_topk, bool use_attn_tp_group = false);
} // namespace qvac_grid
