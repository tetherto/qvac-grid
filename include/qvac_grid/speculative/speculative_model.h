#pragma once

#include <ATen/ATen.h>
#include "qvac_grid/model_executor/cuda_graph_init.h"
#include "qvac_grid/model_executor/forward_mode.h"
#include "qvac_grid/speculative/request_view.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <optional>
#include <memory>
#include <string>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace qvac_grid {

class AttentionBackend;
class RequestToTokenPool;
class DSATokenToKVPool;
class PagedAttentionKvPool;
class MambaStatePool;
struct ForwardBatch;
struct SpeculativeDpStep;

// Algorithm-level speculative worker selection.  Model families provide a
// draft-model adapter; schedulers and graph runners only depend on this
// contract and never dispatch on a concrete model class.
enum class SpeculativeAlgorithm {
  NONE,
  EAGLE,
  EAGLE3,
  DSPARK,
  DFLASH,
  FROZEN_KV_MTP,
  STANDALONE,
  NGRAM,
};

[[nodiscard]] constexpr std::string_view
speculative_algorithm_name(SpeculativeAlgorithm algorithm) noexcept {
  switch (algorithm) {
  case SpeculativeAlgorithm::NONE:
    return "NONE";
  case SpeculativeAlgorithm::EAGLE:
    return "EAGLE";
  case SpeculativeAlgorithm::EAGLE3:
    return "EAGLE3";
  case SpeculativeAlgorithm::DSPARK:
    return "DSPARK";
  case SpeculativeAlgorithm::DFLASH:
    return "DFLASH";
  case SpeculativeAlgorithm::FROZEN_KV_MTP:
    return "FROZEN_KV_MTP";
  case SpeculativeAlgorithm::STANDALONE:
    return "STANDALONE";
  case SpeculativeAlgorithm::NGRAM:
    return "NGRAM";
  }
  return "NONE";
}

struct SpeculativeDraftCapabilities {
  bool batch_decode = false;
  bool cuda_graph = false;
  bool draft_extend = false;
  bool reusable_step_state = false;
};

// One request's extend slice. Tail is the next prompt token for a middle
// chunk or the sampled device token for the final chunk. Input rows remain
// request-relative.
struct SpeculativePrefillRequest {
  std::int64_t state_slot = 0;
  std::int64_t start = 0;
  at::Tensor token_ids;
  at::Tensor positions;
  at::Tensor hidden_states;
  at::Tensor tail_token;
  bool seed = false;
  // Target-produced text/image embeddings for this unrotated extend slice.
  at::Tensor input_embeds;
  // [3, tokens] M-RoPE positions of the slice when the target forward carried
  // image requests (undefined for text batches).
  at::Tensor mrope_positions;
};

// Preserve the packed storage across request-slice boundaries. If slices came
// from different forwards or have gaps, concatenate normally. Checking storage,
// strides and offsets prevents exposing unrelated rows.
[[nodiscard]] inline at::Tensor
pack_speculative_prefill_rows(std::span<const at::Tensor> rows) {
  if (rows.empty() || !rows.front().defined() || rows.front().dim() == 0)
    throw std::invalid_argument("packed prefill requires tensor rows");
  const auto &first = rows.front();
  bool adjacent = first.is_contiguous();
  std::int64_t offset = first.storage_offset();
  std::int64_t count = 0;
  for (const auto &row : rows) {
    if (!row.defined() || row.dim() != first.dim())
      throw std::invalid_argument("incompatible packed prefill rows");
    adjacent &= row.is_contiguous() && row.device() == first.device() &&
        row.scalar_type() == first.scalar_type() &&
        row.sizes().slice(1) == first.sizes().slice(1) &&
        row.strides() == first.strides() &&
        row.storage().unsafeGetStorageImpl() == first.storage().unsafeGetStorageImpl() &&
        row.storage_offset() == offset;
    count += row.size(0);
    offset += row.numel();
  }
  if (!adjacent)
    return at::cat(at::TensorList(rows.data(), rows.size()), 0);
  auto shape = first.sizes().vec();
  shape[0] = count;
  return first.as_strided(shape, first.strides());
}

// Algorithm-generic output of a draft model forward.  Hidden-state meaning is
// defined by the selected algorithm/model adapter.
struct SpeculativeDraftOutput {
  at::Tensor logits;
  at::Tensor hidden_states;
};

// Opaque tensors shared between draft steps. Qwen uses this for QSA indices;
// other adapters may expose different model-owned state without leaking those
// details into the generic speculative worker or CUDA-graph orchestration.
using SpeculativeStepState = std::vector<at::Tensor>;

// Model-family boundary of the draft worker and its model runner. The
// speculative coordinator owns acceptance and lifecycle transitions while
// adapters own weights, cache layout, position encoding, and model-specific
// forward kernels.
class SpeculativeDraftModel {
public:
  virtual ~SpeculativeDraftModel() = default;

  // Typed draft execution hooks used only through the shared ModelRunner.
  virtual void load_weights() { throw std::logic_error("draft weight loading unsupported"); }
  // The draft runner's ModelRunner.init_cuda_graphs inputs (ordinary graphs
  // only; speculative graphs belong to the speculative worker).
  [[nodiscard]] virtual CudaGraphInit cuda_graph_init() { return {}; }
  virtual void bind_memory_pool(std::shared_ptr<RequestToTokenPool>,
                                std::shared_ptr<DSATokenToKVPool>) {
    throw std::logic_error("draft pool binding unsupported");
  }
  virtual void bind_paged_memory_pools(
      const std::vector<std::shared_ptr<PagedAttentionKvPool>>&,
      const std::vector<std::shared_ptr<MambaStatePool>>&) {
    throw std::logic_error("paged draft pool binding unsupported");
  }
  virtual void set_dp_step(const SpeculativeDpStep* step) {
    if (step) throw std::logic_error("draft model does not support attention DP");
  }
  virtual void forward_idle(ForwardMode, std::int64_t, AttentionBackend&) {
    throw std::logic_error("draft model does not support an idle shard");
  }
  virtual ForwardBatch graph_batch(ForwardMode, const at::Tensor&, const at::Tensor&,
                                   const at::Tensor&) const;

  [[nodiscard]] virtual SpeculativeAlgorithm algorithm() const noexcept = 0;
  [[nodiscard]] virtual std::string_view architecture() const noexcept = 0;
  [[nodiscard]] virtual SpeculativeDraftCapabilities
  capabilities() const noexcept = 0;

  [[nodiscard]] virtual bool begin_sequence(std::int64_t state_slot) = 0;
  [[nodiscard]] virtual bool reserve_sequence(std::int64_t state_slot,
                                              std::int64_t target_length) = 0;
  virtual void truncate_sequence(std::int64_t state_slot,
                                 std::int64_t target_length) = 0;
  virtual void end_sequence(std::int64_t state_slot) = 0;
  [[nodiscard]] virtual std::int64_t
  sequence_length(std::int64_t state_slot) const = 0;
  // The draft layer's KV shares the target's token slots (the draft reads the
  // target's req_to_token): an external sequence maps only the positions the
  // request allocator places, starting with the prefix_length cached tokens
  // whose draft KV is already there.
  virtual void begin_external_sequence(std::int64_t state_slot,
                                       std::int64_t prefix_length) = 0;
  virtual void assign_locations(std::int64_t state_slot, std::int64_t start,
                                std::span<const std::int32_t> locations) = 0;

  [[nodiscard]] virtual SpeculativeDraftOutput
  prefill(const at::Tensor &token_ids, const at::Tensor &positions,
          const at::Tensor &target_hidden_states, std::int64_t state_slot) = 0;
  // One request-major packed extend. Output logits/hidden states contain
  // only each request's last row; step_state_rows retains all attention rows.
  [[nodiscard]] virtual SpeculativeDraftOutput
  prefill_batch(const at::Tensor &token_ids, const at::Tensor &positions,
                const at::Tensor &target_hidden_states,
                std::span<const std::int64_t> state_slots,
                std::span<const std::int64_t> starts,
                std::span<const std::int32_t> lengths,
                const at::Tensor &input_embeds = {}) = 0;
  [[nodiscard]] virtual SpeculativeDraftOutput
  decode(const at::Tensor &token_ids, const at::Tensor &positions,
         const at::Tensor &target_hidden_states, std::int64_t state_slot,
         bool reuse_step_state = false) = 0;
  [[nodiscard]] virtual SpeculativeDraftOutput
  decode_batch(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &target_hidden_states,
               const at::Tensor &state_indices) = 0;
  [[nodiscard]] virtual SpeculativeDraftOutput
  decode_graph(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &target_hidden_states,
               const at::Tensor &state_indices,
               const SpeculativeStepState *reused_step_state = nullptr) = 0;
  // Execute the complete multi-step draft loop captured by the speculative
  // graph. The result is the GPU-resident proposal chain, including the seed
  // token in column zero. Model adapters own attention metadata and top-k
  // selection.
  [[nodiscard]] virtual at::Tensor draft_graph(
      const at::Tensor &seed_token, const at::Tensor &positions,
      const at::Tensor &target_hidden_states, const at::Tensor &state_indices,
      const SpeculativeStepState &seed_step_state,
      std::size_t num_draft_tokens, std::span<ForwardBatch> attention_batches) = 0;
  [[nodiscard]] virtual AttentionBackend& draft_attention_backend(
      std::size_t step, std::size_t num_draft_tokens) = 0;
  [[nodiscard]] virtual AttentionBackend& draft_extend_attention_backend() = 0;
  // The QSA selection of the last row of the most recent forward.
  [[nodiscard]] virtual SpeculativeStepState step_state() const = 0;
  // Every row's QSA selection of the most recent forward (a multi-row draft
  // extend seeds the next proposal from the accepted row, not the last).
  [[nodiscard]] virtual SpeculativeStepState step_state_rows() const = 0;
  [[nodiscard]] virtual SpeculativeDraftOutput
  extend_graph(const at::Tensor &token_ids, const at::Tensor &positions,
               const at::Tensor &target_hidden_states,
               const at::Tensor &state_indices,
               const at::Tensor &select_index, ForwardBatch& attention_batch) = 0;
};

struct SpeculativeModelOutput {
  std::vector<std::uint32_t> token_ids;
  std::size_t accepted_draft_tokens = 0;
  bool stopped = false;
  bool used_fallback = false;
  bool draft_disabled = false;
  // KV positions the step committed on the device (accepted drafts plus
  // the bonus token; more than token_ids when the request stopped).
  std::int64_t committed_tokens = 0;
  at::Tensor logprobs, top_values, top_indices;  // host, accepted token rows
  bool grammar_advanced = false;
  std::optional<std::string> grammar_error;
};

// The MLP-synchronized attention-DP facts of one speculative step or draft
// prefill (gathered onto the batch the spec worker runs), in attention-DP rank
// order. A decode step carries request counts (each phase scales them by its
// width); a draft prefill carries extend tokens and its logits rows (requests).
// Votes are MIN-reduced over the shards.
struct SpeculativeDpStep {
  std::vector<std::int64_t> num_tokens, num_tokens_for_logprob;
  bool can_run_decode_cuda_graph = false;
  bool can_run_draft_cuda_graph = false;
};

// A launched speculative step (a model worker's launch_speculative_step).
struct SpeculativeStep {
  std::vector<std::int64_t> state_slots;
  std::vector<std::int64_t> recurrent_slots;
  std::size_t buffer = 0;
  // This round's verify width (drafts + 1); adaptive speculation varies it.
  std::int64_t verify_width = 0;
  // Prefix-cache tracking: each row's track slot (recurrent pool slot) and
  // the interval whose crossing it records; empty when not tracking.
  std::vector<std::int64_t> track_slots;
  std::int64_t track_interval = 0;
  // The prepared commit steps, when the worker already produced the last
  // accepted and interval-crossing recurrent steps.
  at::Tensor last_correct_step, track_step;
  at::Tensor logprobs, top_values, top_indices;  // pinned host [B, width, ...]
  std::vector<bool> return_logprobs;
  std::vector<std::int64_t> top_logprobs;
};

// One request of a whole EAGLE round (draft, verify, eagle_sample, draft
// extend): its request slot, its sequence length before the round, its newest
// token (the draft root), its track slot, and whether it finished since the
// round was planned (it rides; its result is dropped).
struct SpeculativeRoundRow {
  std::int64_t state_slot = 0;
  std::int64_t seq_len = 0;
  std::int64_t bonus_token = 0;
  std::int64_t track_slot = 0;
  bool zombie = false;
};

// What the scheduler reads back from an EAGLE round, on the host: contiguous
// int32 predictions, each request's accepted verify rows (-1 past its
// accepted length) and accepted length, and with logprobs the accepted
// tokens' logprobs [bs, steps + 1] and top logprobs [bs, steps + 1, k].
struct SpeculativeRoundOutput {
  at::Tensor predict, accept_index, accept_lens;
  at::Tensor logprobs, top_values, top_indices;
};

struct SpeculativeDecodeRequest {
  std::int64_t state_slot = 0;
  std::uint32_t current_token = 0;
  std::int64_t current_position = 0;
  std::size_t remaining_generation_tokens = 0;
  std::vector<std::int64_t> stop_token_ids;
  bool ignore_eos = false;
  std::size_t generated_tokens_before = 0;
  std::size_t min_new_tokens = 0;
};

} // namespace qvac_grid
