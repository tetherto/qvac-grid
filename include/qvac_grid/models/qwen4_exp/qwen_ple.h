#pragma once
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include "qvac_grid/models/qwen4_exp/qwen_extend_track.h"

#include <ATen/ATen.h>

#include <array>
#include <cstdint>
#include <span>
#include <deque>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/layers/packed_ngram_plan.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;
class NcclGroup;
class QwenDpRows;

// Packed ordinary-prefill convolution and physical-slot writeback.
// Prefix sums/maps and unique, disjoint nonzero main/tracking slots are owned
// by the caller; slot zero is reserved and never written.
[[nodiscard]] at::Tensor qwen_ple_varlen_convolution(
    PackageKernels& kernels, const at::Tensor& x, const at::Tensor& weight,
    const at::Tensor& state, const at::Tensor& slots,
    const at::Tensor& query_start, const at::Tensor& requests,
    const at::Tensor& offsets, std::int64_t dilation,
    const at::Tensor& track_slots = {}, const at::Tensor& track_offsets = {});

// Stateful configured-layer PLE decode in LibTorch.
// The 51.2-GB FP8 hash table remains mmap-backed on the host; only the selected
// 16x160 rows are copied to the GPU for each token.
class QwenPleDecode final {
public:
  QwenPleDecode(TorchCheckpoint &checkpoint, const QwenModelConfig &config, const at::Device &device,
                std::int64_t state_slots, std::int64_t layer_index = 1,
                std::int64_t eos_token_id = 248044,
                std::shared_ptr<MambaStatePool> state_pool = nullptr,
                bool pinned_gather = false, bool defer_state_pool = false,
                std::shared_ptr<NcclGroup> embedding_group = nullptr,
                ModelWeights *weights = nullptr, std::int64_t max_prefill_tokens = 16384);

  void bind_state_pool(std::shared_ptr<MambaStatePool> state_pool);
  // Grows the persistent prefill workspace to at least `tokens` rows. Prefill
  // graphs capture buckets up to the chunked prefill size, which may exceed
  // --max-prefill-tokens.
  void reserve_prefill_workspace(std::int64_t tokens);

  void reset_state();
  void prepare_sequence();
  void copy_state_from(const QwenPleDecode &source);

  // Adds the PLE contribution to BF16 hyperconnection states [batch,10240].
  [[nodiscard]] at::Tensor forward(const at::Tensor &branch_states,
                                   const at::Tensor &token_ids,
                                   const at::Tensor &state_indices);

  // Perform the token-dependent mmap lookup and advance the CPU n-gram
  // history. Serving calls this outside CUDA graph capture, then supplies the
  // fixed-shape embedding to forward_with_embedding during capture/replay.
  [[nodiscard]] at::Tensor prepare_embedding(const at::Tensor &token_ids,
                                             const at::Tensor &state_indices);
  // Device-side counterpart for an overlapped decode step: hashes the n-gram
  // of each request's device history and its token (int64 [batch], on the
  // device) and advances the device history. Returns the int64 [batch,16]
  // lookup ids; the host history is advanced separately (advance_history)
  // once the token is read back.
  [[nodiscard]] at::Tensor prepare_embedding_device(const at::Tensor &token_ids,
                                                    const at::Tensor &state_indices);

  [[nodiscard]] at::Tensor prepare_embedding_token(std::int64_t token_id,
                                                   std::int64_t state_slot);
  // Append the consumed tokens to the slot's n-gram history (after a
  // speculative commit).
  void advance_history(std::int64_t state_slot,
                       std::span<const std::int64_t> tokens);

  // Device mirror of the n-gram history for speculative decoding: TARGET_VERIFY
  // reads it and each step advances it on the device, so a step can launch
  // before the host has seen the previous one. upload_history copies a slot's
  // host history when speculation starts; the host history is advanced with the
  // same tokens once they are read back.
  void upload_history(std::int64_t state_slot);
  // [requests, 2]: the last two consumed tokens of each slot (int64 slots).
  [[nodiscard]] at::Tensor
  target_verify_context(const at::Tensor &state_slots) const;
  // Consumes the first counts[i] of tokens[i] ([requests, width] int64) for
  // each slot.
  void advance_history_device(const at::Tensor &state_slots,
                              const at::Tensor &tokens,
                              const at::Tensor &counts);
  // The PLE commit for TARGET_VERIFY on a shared-commit target (DFLASH):
  // per-step contexts [rows, steps, 2], bound to the state pool's n-gram part
  // with the device history, which the verify commit scatters.
  void reserve_verify_context(std::int64_t rows, std::int64_t steps);
  // Step t of row i: the context after consuming tokens[i, 0..t].
  void write_verify_context(const at::Tensor &state_slots, const at::Tensor &tokens);

  // GPU-only PLE decode body. The prepared embedding is BF16 [batch,2560]
  // and may be copied into a static graph input between replays. Under
  // attention DP (`dp`), prepared lookup ids are gathered over DP for the
  // TP-sharded table.
  [[nodiscard]] at::Tensor
  forward_with_embedding(const at::Tensor &branch_states,
                         const at::Tensor &embedding,
                         const at::Tensor &state_indices,
                         const QwenDpRows *dp = nullptr);
  // An empty attention-DP shard joins its peers' TP-sharded table lookup with
  // zero ids for its padded rows.
  void forward_idle(const QwenDpRows &dp);

  // GPU-only multi-row prefill body: one request's rows, or with
  // target_verify, TARGET_VERIFY over state_indices.size(0) requests of equal
  // row counts. Unlike the ordinary batched decode body, each request's rows
  // advance the dilated convolution sequentially. target_verify keeps the
  // live short-convolution state and writes each verified step's window to the
  // pool's speculative state instead.
  // track: this extend's prefix-cache checkpoint (one row), or null.
  [[nodiscard]] at::Tensor forward_prefill_with_embedding(
      const at::Tensor &branch_states, const at::Tensor &embedding,
      const at::Tensor &state_indices, bool target_verify = false,
      const QwenExtendTrack *track = nullptr);
  [[nodiscard]] at::Tensor forward_target_verify_with_context(
      const at::Tensor &branch_states, const at::Tensor &token_ids,
      const at::Tensor &history_context, const at::Tensor &state_indices,
      const QwenDpRows *dp = nullptr);

  [[nodiscard]] at::Tensor forward_prefill(const at::Tensor &branch_states,
                                           const at::Tensor &token_ids,
                                           const at::Tensor &state_indices,
                                           const QwenExtendTrack *track = nullptr);

  // Prefills multiple request-major sequences in one packed GPU pass.
  // state_indices contains one device-resident recurrent slot per sequence;
  // state_slots is its matching CPU mirror for n-gram history bookkeeping.
  // start_locs and sequence_lens describe contiguous, gap-free request rows.
  [[nodiscard]] at::Tensor
  forward_prefill_packed(const at::Tensor &branch_states,
                         const at::Tensor &token_ids,
                         const at::Tensor &state_indices,
                         const std::vector<std::int32_t> &start_locs,
                         const std::vector<std::int32_t> &sequence_lens,
                         const std::vector<std::int64_t> &state_slots,
                         const QwenExtendTrack *track = nullptr,
                         PackedNgramPlan *plan = nullptr,
                         const at::Tensor &host_input_ids = {},
                         const QwenDpRows *dp = nullptr);

  [[nodiscard]] const std::vector<std::array<std::int64_t, 16>> &
  last_lookup_ids() const;
  [[nodiscard]] std::int64_t prefill_workspace_capacity_tokens() const noexcept {
    return prefill_workspace_capacity_tokens_;
  }

private:
  // The short convolution's track snapshot: each tracked row's state window
  // at its aligned offset (the same [previous nine | rows] gather as the
  // final state), into its track slot.
  void track_convolution(const at::Tensor &gated_norm, const at::Tensor &previous_rows,
                         const std::vector<std::int64_t> &starts,
                         const std::vector<std::int64_t> &lengths, const QwenExtendTrack &track);
  // _qwen4_ngram_hash_kernel over int64 [rows,3] contexts: [rows,16] lookup ids.
  [[nodiscard]] at::Tensor ngram_lookup_ids(const at::Tensor &contexts) const;
  struct LookupIdsHash {
    [[nodiscard]] std::size_t operator()(
        const std::array<std::int64_t, 16> &ids) const noexcept;
  };

  [[nodiscard]] at::Tensor grouped_norm(const at::Tensor &input,
                                        const at::Tensor &weight) const;
  [[nodiscard]] std::array<std::int64_t, 16>
  lookup_ids(std::int64_t token, std::int64_t state_slot) const;
  [[nodiscard]] std::array<std::int64_t, 16>
  lookup_ids(std::int64_t token,
             const std::array<std::int64_t, 2> &history) const;
  [[nodiscard]] at::Tensor
  gather_embedding(const std::array<std::int64_t, 16> &ids);
  [[nodiscard]] at::Tensor
  gather_embeddings(const std::vector<std::array<std::int64_t, 16>> &ids);
  [[nodiscard]] at::Tensor
  lookup_ids_tensor(const std::vector<std::array<std::int64_t, 16>> &ids);
  // The pinned-table lookup of int64 ids, summed over the embedding's TP group;
  // under attention DP the ids are gathered over DP first and the result
  // returns to this shard's rows.
  [[nodiscard]] at::Tensor
  materialize_embedding(const at::Tensor &embedding_or_ids,
                        const QwenDpRows *dp = nullptr);
  [[nodiscard]] at::Tensor
  run_prefill_convolution(const at::Tensor &gated_norm,
                          const at::Tensor &state_indices,
                          const at::Tensor &sequence_ids,
                          const at::Tensor &token_offsets,
                          std::int64_t row_width);
  [[nodiscard]] std::span<std::array<std::int64_t, 2>> histories();
  [[nodiscard]] std::span<const std::array<std::int64_t, 2>> histories() const;

  QwenModelConfig config_;
  std::int64_t hyper_width_, embedding_heads_, embedding_head_dim_, embedding_shard_rows_, state_width_;
  TorchCheckpoint &checkpoint_;
  at::Device device_;
  std::string prefix_;
  std::int64_t eos_token_id_;
  std::vector<std::array<std::int64_t, 2>> local_histories_;
  at::Tensor history_device_;  // int64 [slots, 2]
  at::Tensor verify_context_;  // int64 [rows, steps, 2] (shared-commit verify)
  std::shared_ptr<MambaStatePool> state_pool_;
  std::size_t state_layer_ = 0;
  std::int64_t state_slots_ = 0;
  mutable std::vector<std::array<std::int64_t, 16>> last_lookup_ids_;
  at::Tensor last_lookup_ids_device_;
  std::array<std::int64_t, 3> multipliers_{};
  std::array<std::int64_t, 16> vocab_sizes_{};
  std::array<std::int64_t, 16> offsets_{};
  at::Tensor embedding_scale_;
  std::shared_ptr<ReplicatedLinear> key_proj_, value_proj_;
  at::Tensor norm_key_weight_;
  at::Tensor norm_query_weight_;
  at::Tensor norm_conv_weight_;
  at::Tensor conv_weight_;
  at::Tensor conv_state_;
  at::Tensor pinned_embedding_table_;
  std::shared_ptr<NcclGroup> embedding_group_;
  std::int64_t embedding_vocab_start_ = 0;
  std::int64_t embedding_vocab_end_ = 0;
  // The pinned-table gather, n-gram hash and packed prefill convolution
  // launch through the Qwen4Exp kernel package (compiled at run time); null
  // selects the reference paths of component tests.
  PackageKernels *package_kernels_{nullptr};
  std::int64_t prefill_workspace_capacity_tokens_ = 0;
  at::Tensor prefill_sequence_ids_;
  at::Tensor prefill_token_offsets_;
  at::Tensor prefill_identity_offsets_;
  at::Tensor multipliers_gpu_;
  at::Tensor vocab_sizes_gpu_;
  at::Tensor offsets_gpu_;
  std::unordered_map<std::array<std::int64_t, 16>, at::Tensor, LookupIdsHash>
      embedding_cache_;
  std::deque<std::array<std::int64_t, 16>> embedding_cache_order_;
  std::size_t embedding_cache_capacity_ = 4096;
};

} // namespace qvac_grid
