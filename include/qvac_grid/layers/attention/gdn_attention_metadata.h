#pragma once

#include "qvac_grid/kernels/triton_specialization.h"
#include "qvac_grid/layers/attention/gdn_verify_tuples.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
class PackageKernels;
class MambaStatePool;

// Ordinary padding uses the pool's reserved slot zero; verify replay may
// instead request the discard sentinel.
// The caller supplies the number of real requests before graph/MLP padding.
[[nodiscard]] std::vector<std::int32_t> resolve_mamba_cache_indices(
    const std::vector<std::int64_t>& request_rows,
    const std::vector<std::int64_t>& request_to_state,
    std::int64_t capacity, std::int64_t real_requests,
    std::int32_t padding_index = 0);

// Issue once at the last linear-attention layer, after every layer's working
// state is final.
void track_mamba_states_all_layers(
    const PackageKernels& kernels, MambaStatePool& pool,
    const at::Tensor& cache_indices, const at::Tensor& track_mask,
    const at::Tensor& track_indices, std::int64_t batch_size,
    bool check_freed_slots = false);

// Shared GDNAttnBackend metadata and speculative state operations. Model
// adapters supply pool indices; no model class is part of this contract.
// The chunk-state buffer an extend's unaligned track rows read from:
// FLA's Triton chunk states h (the state before each 64-token chunk,
// (len - 1) / 64 + 1 per sequence) or FlashInfer's state checkpoints (the
// state after each complete chunk, len / 64 per sequence).
enum class ChunkStateLayout { TritonChunkStates, FlashInferCheckpoints };

// Extend prefix-cache checkpoints of one forward: conv and SSM state rows, and
// for FlashInfer the checkpoint plan. Undefined when no sequence is tracked.
struct GatedDeltaExtendTrack {
  at::Tensor conv_indices;   // int64 [n, conv_kernel - 1]: token rows
  at::Tensor conv_dst;       // int64 [n]: destination state slots
  at::Tensor h_src;          // int64: rows of the chunk states / checkpoints
  at::Tensor h_dst;
  at::Tensor final_src;      // int64: working slots (chunk-aligned rows)
  at::Tensor final_dst;
  // FlashInferCheckpoints with an unaligned tracked row: checkpoint every
  // `chunk` tokens of every sequence (cu_starts int64 [N + 1]).
  at::Tensor checkpoint_cu_starts;
  std::int64_t num_checkpoints = 0;
  std::int64_t checkpoint_every_n_tokens = 0;
  [[nodiscard]] bool defined() const { return conv_dst.defined(); }
};

// track_seqlens[i] < 0 leaves sequence i untracked; otherwise its state after
// track_seqlens[i] - prefix_lens[i] floored to `chunk` tokens of this extend
// goes to slot track_slots[i]: conv from the raw inputs, SSM from the final
// state (chunk-aligned) or the chunk state of `layout`.
[[nodiscard]] GatedDeltaExtendTrack make_gated_delta_extend_track(
    const std::vector<std::int64_t>& extend_lens, const std::vector<std::int64_t>& prefix_lens,
    const std::vector<std::int64_t>& track_seqlens, const std::vector<std::int64_t>& track_slots,
    const std::vector<std::int64_t>& working_slots, std::int64_t conv_state_len,
    std::int64_t chunk, ChunkStateLayout layout, const at::Device& device);

// Per-forward inputs of every GDN layer.
class AttentionBackend;
struct ForwardBatch;
struct GatedDeltaBatch {
  AttentionBackend* backend = nullptr;
  bool piecewise_graph = false;
  bool decode = false;
  std::int64_t num_sequences = 0;
  std::int64_t num_tokens = 0;
  at::Tensor cache_indices;  // int32 [N]: state slot of each sequence
  // Set while a CUDA graph is captured (get_is_capture_mode()): the model's
  // alt stream, on which in_proj_ba overlaps in_proj_qkvz below 1024 tokens.
  std::optional<c10::cuda::CUDAStream> alt_stream;
  // Extend only.
  at::Tensor query_start_loc;    // int32 [N + 1]
  at::Tensor has_initial_state;  // bool [N]: prefix length > 0
  std::int64_t max_extend_len = 0;
  std::vector<std::int32_t> extend_lens_cpu;
  at::Tensor checkpoint_cu_starts;
  std::int64_t num_checkpoints = 0;
  std::int64_t checkpoint_every_n_tokens = 0;
  at::Tensor chunk_indices_64;   // fla prepare_chunk_indices(cu_seqlens, 64)
  at::Tensor chunk_offsets_64;   // fla prepare_chunk_offsets(cu_seqlens, 64)
  std::int64_t num_chunks_64 = 0;
  std::int64_t chunk_o_bt = 64;  // chunk_fwd_o block size
  at::Tensor chunk_indices_o;
  std::int64_t num_chunks_o = 0;

  // Extend prefix-cache checkpoints; undefined when no sequence is tracked.
  at::Tensor track_conv_indices;   // int64 [n, conv_kernel - 1]: token rows
  at::Tensor track_conv_dst;       // int64 [n]: destination state slots
  at::Tensor track_ssm_h_src;      // int64: rows of the chunk states h
  at::Tensor track_ssm_h_dst;
  at::Tensor track_ssm_final_src;  // int64: working slots (chunk-aligned rows)
  at::Tensor track_ssm_final_dst;

  void set_extend_tracking(const GatedDeltaExtendTrack& track);

  // extend_lens / prefix_lens: host per-sequence counts.
  [[nodiscard]] static GatedDeltaBatch extend(const std::vector<std::int64_t>& extend_lens,
                                              const std::vector<std::int64_t>& prefix_lens,
                                              const at::Tensor& cache_indices,
                                              bool needs_chunk_metadata = true);
  // ScheduleBatch mamba_track_*: track_seqlens[i] < 0 leaves sequence i
  // untracked; otherwise its state after track_seqlens[i] - prefix floored to
  // `chunk` tokens of this extend is copied into slot track_slots[i]:
  // conv from the raw inputs, SSM from the final state (aligned) or the
  // bf16 chunk state h.
  void set_extend_tracking(const std::vector<std::int64_t>& extend_lens,
                           const std::vector<std::int64_t>& prefix_lens,
                           const std::vector<std::int64_t>& track_seqlens,
                           const std::vector<std::int32_t>& track_slots,
                           const std::vector<std::int32_t>& working_slots,
                           std::int64_t conv_state_len, std::int64_t chunk = 64,
                           ChunkStateLayout layout = ChunkStateLayout::TritonChunkStates);
  [[nodiscard]] static GatedDeltaBatch decode_step(const at::Tensor& cache_indices);

  // EAGLE target verify (ForwardMode.TARGET_VERIFY): draft_tokens tokens per
  // sequence, per-token states written to the speculative scratch row given by
  // intermediate_indices (build_verify_intermediate_state_indices) instead of
  // advancing the persistent state (DISABLE_STATE_UPDATE).
  bool target_verify = false;
  std::int64_t draft_tokens = 0;
  at::Tensor intermediate_indices;  // int32 [N]
  // A positional mapping can send multiple padding sequences to one discard row.
  std::optional<std::int64_t> positional_scratch_rows;
  [[nodiscard]] static GatedDeltaBatch positional_target_verify(const at::Tensor& cache_indices,
      std::int64_t draft_tokens, std::int64_t discard_row, std::int64_t real_sequences);
  // --enable-linear-replayssm-spec: each row's ReplaySSM ring row (its
  // request row, -1 for padding; hybrid_linear_attn_backend
  // replayssm_ring_indices). Undefined without the ring.
  at::Tensor replay_indices;  // int32 [N]
  // Draft trees (topk > 1, HAS_EAGLE_TREE_CUSTOM_ATTN_MASK): each row's
  // first-child and next-sibling tree links [N, draft_tokens]
  // (build_tree_kernel_efficient), and the parent buffer the conv kernel
  // fills for the recurrent kernel. Undefined for a linear chain.
  at::Tensor retrieve_next_token, retrieve_next_sibling, retrieve_parent_token;
  // Rows from real_sequences on (a CUDA graph bucket's padding, cache index
  // -1) get empty query ranges; -1 means every row is real.
  [[nodiscard]] static GatedDeltaBatch target_verify_step(const at::Tensor& cache_indices,
                                                          std::int64_t draft_tokens,
                                                          const at::Tensor& intermediate_indices,
                                                          std::int64_t real_sequences = -1);
  // HybridLinearAttnBackend target-verify metadata, independent of the
  // proposal algorithm and draft model. Working/scratch slots are supplied
  // by the target; tree links are borrowed from this forward's TreeSpecInput.
  [[nodiscard]] static GatedDeltaBatch target_verify_batch(
      const ForwardBatch&, const at::Tensor& cache_indices,
      const at::Tensor& intermediate_indices);
};

// One extend's backend metadata, shared by all linear-attention layers.
// Breakable graph eager bridges retain this owner in their live batch holder;
// replace it before each forward, never cache it by shape across requests.
// Legacy adapters supply prefix flags on first use. Later layers must describe
// the same forward; a mismatch is rejected instead of reusing stale metadata.
class GatedDeltaExtendPlan {
 public:
  [[nodiscard]] const GatedDeltaBatch& prepare(
      const std::vector<std::int64_t>& extend_lens,
      const std::vector<std::int64_t>& prefix_lens,
      const at::Tensor& cache_indices, bool needs_chunk_metadata = true);
 private:
  std::optional<GatedDeltaBatch> batch_;
  std::vector<std::int64_t> lengths_;
  std::vector<bool> initial_;
  bool needs_chunk_metadata_ = true;
};

// Through _fused_commit_track_indices_kernel: per request the verify step of
// its last accepted token and, with prefix-cache tracking, the step whose
// state crosses a track_interval boundary (-1 when it does not). accept_index
// int32 [N, depth] holds rows of the N*draft_tokens verify tokens; accept_lens
// int32 [N]; seq_lens int64 [N] before verify (undefined: no tracking).
// Returns int64 [N] tensors (track undefined).
struct VerifyCommitSteps {
  at::Tensor last_correct;
  at::Tensor track;
};
[[nodiscard]] VerifyCommitSteps verify_commit_steps(const PackageKernels& kernels,
                                                    const at::Tensor& accept_index,
                                                    const at::Tensor& accept_lens,
                                                    const at::Tensor& seq_lens,
                                                    std::int64_t draft_tokens,
                                                    std::int64_t track_interval);

// Copies each request's accepted verify-step SSM state and conv window from
// the speculative scratch into its persistent slot, and the interval-crossing
// step into its track slot. state_indices int32 [N] (the verify batch rows'
// slots), track_indices int64 [N] or undefined. With the lossless tuple
// verify the SSM states are replayed from the tuples instead
// (replay_gdn_verify_tuples), the track slots first.
void commit_verify_states(const PackageKernels& kernels, MambaStatePool& pool,
                          const at::Tensor& state_indices, const VerifyCommitSteps& steps,
                          const at::Tensor& track_indices);
// The same commit for the pool's PLE short-convolution windows and bound
// n-gram context (no-op without PLE layers). Called by commit_verify_states.
void commit_ple_verify_states(const PackageKernels& kernels, MambaStatePool& pool,
                              const at::Tensor& state_indices, const VerifyCommitSteps& steps,
                              const at::Tensor& track_indices);
// commit_verify_states' launch arguments. fused_mamba_state_scatter_with_mask:
// dst [layers, slots, ...] persistent states, src [layers, rows, steps, ...]
// per-step snapshots, int32 idx/step/src_rows [requests].
// fused_conv_window_scatter_multi over one conv type: its metadata row and
// the working (idx1, st1) and checkpoint (idx2, st2) slots and steps.
TritonLaunchArgs commit_state_scatter_args(const at::Tensor& src, const at::Tensor& dst,
    const at::Tensor& idx, const at::Tensor& step, const at::Tensor& src_rows);
TritonLaunchArgs commit_conv_scatter_args(const at::Tensor& meta, const at::Tensor& idx1,
    const at::Tensor& st1, const at::Tensor& idx2, const at::Tensor& st2, std::int64_t n1,
    const at::Tensor& src, const at::Tensor& dst);
// The pool tensors commit_verify_states reads (PLE and n-gram ones may be
// undefined; the tuples replace intermediate_temporal under the tuple verify).
struct CommitVerifyStateTensors {
  at::Tensor temporal, intermediate_temporal, convolution, intermediate_convolution,
      convolution_metadata;
  at::Tensor ple_convolution, ple_intermediate_convolution, ple_metadata;
  at::Tensor ngram_context, ngram_intermediate_context;
  GDNVerifyTuples tuples;
};
// (kernel, key) of every run-time Triton launch commit_verify_states makes
// for 1 to max_requests requests, with or without checkpoint slots.
[[nodiscard]] std::vector<std::pair<std::string, std::string>> commit_verify_states_warmup_keys(
    const CommitVerifyStateTensors& pool, std::int64_t max_requests);
// Compiles them for a pool with per-step snapshots, before serving.
void prepare_commit_verify_states(const PackageKernels& kernels, MambaStatePool& pool,
                                  std::int64_t max_requests);

}  // namespace qvac_grid
