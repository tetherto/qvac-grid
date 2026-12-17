#pragma once

#include <memory>

#include <ATen/ATen.h>
#include "qvac_grid/scheduler/scheduler.h"
#include "qvac_grid/layers/dp_attention.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace qvac_grid {

namespace layer_boundary { class ResidualStream; }

struct MultimodalProcessorOutput;

struct AttentionSpecInput;
struct LogitsProcessorOutput;
class AttentionBackend;
// Forward-owned, immutable-by-convention model-runner metadata. Every tensor
// in this structure is materialized on one CUDA device by init_new().
struct ForwardBatch {
  // Initialized by the layer stack, cleared when its terminal consumer takes
  // the output, including replay handoffs.
  std::shared_ptr<layer_boundary::ResidualStream> residual_stream;
  // Overlap input IDs and recurrent history already reside on the device.
  bool decode_inputs_from_device = false;

  // Selected by ModelRunner for the breakable prefill backend; zero is eager.
  std::int64_t prefill_cuda_graph_num_tokens = 0;
  ForwardMode forward_mode = ForwardMode::IDLE;
  std::shared_ptr<AttentionSpecInput> spec_info;
  std::optional<ForwardMode> global_forward_mode;
  std::int64_t batch_size = 0;
  std::int64_t num_prefill_reqs = 0;
  std::int64_t seq_lens_sum = 0;
  at::Device device = at::Device(at::kCPU);

  at::Tensor input_ids;
  at::Tensor req_pool_indices;
  at::Tensor seq_lens;
  at::Tensor out_cache_loc;
  bool out_cache_loc_is_physical = false;
  // Graph-pinned storage supplied by attention_with_output.
  at::Tensor attn_output;
  at::Tensor orig_seq_lens;
  at::Tensor out_cache_loc_virtual;
  at::Tensor positions;
  at::Tensor mrope_positions;
  std::vector<std::shared_ptr<const MultimodalProcessorOutput>> mm_inputs;

  at::Tensor extend_seq_lens;
  at::Tensor extend_prefix_lens;
  at::Tensor extend_start_loc;
  at::Tensor extend_cu_seqlens;
  std::optional<std::int64_t> extend_num_tokens;
  std::optional<std::vector<std::int32_t>> extend_prefix_lens_cpu;
  std::optional<std::vector<std::int32_t>> extend_seq_lens_cpu;
  // Host mirrors of the mamba track plan (ScheduleBatch mamba_track_*).
  std::optional<std::vector<std::int64_t>> mamba_track_indices_cpu;
  std::optional<std::vector<bool>> mamba_track_mask_cpu;
  std::optional<std::vector<std::int64_t>> mamba_track_seqlens_cpu;
  std::optional<std::vector<std::int32_t>> extend_logprob_start_lens_cpu;
  std::optional<std::vector<std::int64_t>> extend_input_logprob_token_ids_cpu;
  at::Tensor extend_input_logprob_token_ids_gpu;

  at::Tensor mamba_track_indices;
  // HybridLinearAttnBackend's working slots resolved for this forward. The
  // same snapshot drives target verification and post-verify state commit.
  at::Tensor mamba_cache_indices;
  at::Tensor mamba_track_mask;
  at::Tensor mamba_track_seqlens;
  at::Tensor mamba_cow_src_indices;
  at::Tensor mamba_cow_dst_indices;
  at::Tensor mamba_clear_indices;

  at::Tensor engram_history;
  at::Tensor input_embeds;
  at::Tensor replace_embeds;
  at::Tensor replace_positions;
  at::Tensor token_type_ids;
  at::Tensor encoder_lens;
  at::Tensor encoder_out_cache_loc;
  // GraphSharedOutput rows the logits processor writes FP32 logits into.
  at::Tensor next_token_logits_buffer;

  bool return_logprob = false;
  bool is_prefill_only = false;
  bool is_extend_in_batch = false;
  bool can_run_decode_cuda_graph = false;
  std::optional<std::int64_t> tbo_split_seq_index;
  bool can_run_tbo() const { return tbo_split_seq_index.has_value(); }
  std::int64_t decode_cuda_graph_token_width = 1;
  std::int64_t decode_cuda_graph_bucket_size = 0;
  std::uint64_t decode_cuda_graph_generation = 0;
  bool decode_cuda_graph_captured = false;
  bool can_run_dp_prefill_cuda_graph = false;
  std::int64_t dp_prefill_cuda_graph_max_prefix_len = 0;
  CaptureHiddenMode capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
  bool return_hidden_states_before_norm = false;

  std::vector<std::int64_t> seq_lens_cpu;
  std::vector<std::int64_t> req_pool_indices_cpu;
  std::optional<std::vector<std::int32_t>> top_logprobs_nums;
  std::optional<std::vector<std::vector<std::int64_t>>> token_ids_logprobs;
  std::optional<std::vector<std::int64_t>> global_num_tokens_cpu;
  // Raw scheduler counts survive eager padding; decode graphs select globally.
  std::optional<std::vector<std::int64_t>> original_global_num_tokens_cpu;
  at::Tensor global_num_tokens_gpu;
  // Device-derived DP-local slices, cached for this forward.
  at::Tensor dp_local_start_pos, dp_local_num_tokens;
  // MAX_LEN gathers of whole request windows: bool [global rows, 1], true for
  // the MLP-sync padding rows of every shard. Gathered once per forward by
  // the model that uses it; undefined otherwise.
  at::Tensor dp_moe_padding_rows;
  std::optional<std::vector<std::int64_t>> global_num_tokens_for_logprob_cpu;
  at::Tensor global_num_tokens_for_logprob_gpu;
  std::optional<std::int32_t> global_num_token_non_padded_cpu;
  at::Tensor global_num_token_non_padded;
  at::Tensor num_token_non_padded;
  std::optional<DpPaddingMode> dp_padding_mode;
  std::optional<std::vector<std::int64_t>> global_num_tokens_padded_cpu;
  // Every DP rank's late-layer rows (decoder SWA bounded replay), exchanged
  // in prepare_mlp_sync_batch when an extend is in the batch.
  std::optional<std::vector<std::int64_t>> global_late_layer_num_tokens_cpu;
  // Per-rank first child token counts for eager two-batch MoE stages.
  std::optional<std::vector<std::int64_t>> tbo_first_tokens;
  std::int64_t global_dp_buffer_len = 0;
  bool attn_tp_sequence_sharded = false;

  // Split-prefill continuation state. model_specific_states carries only the
  // branch owned by the local worker rank in process-rank mode. Legacy
  // component tests may hold one per device.
  at::Tensor hidden_states;
  at::Tensor residual;
  std::unordered_map<std::string, at::Tensor> model_specific_states;
  std::int64_t split_index = 0;

  bool forward_metadata_ready = false;
  std::optional<std::int64_t> forward_metadata_planned_bs;
  std::optional<std::int64_t> forward_metadata_planned_num_tokens;
  bool forward_metadata_replan_equivalent = false;

  [[nodiscard]] static ForwardBatch init_new(const ScheduleBatch &batch,
                                             const at::Device &device);
  // init_new's MLP-sync facts (global counts and votes) from a synchronized
  // ScheduleBatch. An overlapped decode step builds its ForwardBatch from
  // device state and takes them from the batch its launch synchronized.
  // `num_input_tokens` is the default unpadded host count (init_new: input rows).
  void init_mlp_sync_fields(const ScheduleBatch &batch, std::int64_t num_input_tokens);
  // init_mlp_sync_metadata for a speculative phase the worker builds from
  // device state: the synchronized per-shard request counts (raw, kept in
  // original_global_num_tokens_cpu for graph buckets), scaled by spec_info's
  // widths (spec_scale_global_num_tokens). Requires spec_info's widths.
  void init_speculative_mlp_sync_fields(const std::vector<std::int64_t>& requests,
      const std::vector<std::int64_t>& logprob_requests, bool can_run_graph);
  void init_dp_graph_counts(const DpAttentionConfig&, std::int64_t tokens_per_request,
      std::int64_t logits_per_request, std::int64_t custom_max_bytes = 0);
  void init_compact_verify_counts(const DpAttentionConfig&, std::int64_t compact_shards);
  void stage_compact_verify_counts(const ForwardBatch& live, std::int64_t slot, bool multiple_shards);
  [[nodiscard]] std::int64_t max_dp_batch_size() const;
  [[nodiscard]] std::int64_t num_tokens() const noexcept;
  // The owned upload source is usable only while the device input is unchanged.
  // Device-produced/modified speculative inputs have no host snapshot.
  [[nodiscard]] at::Tensor host_input_ids() const;
  [[nodiscard]] bool all_tensors_on_device() const;
  void mark_forward_metadata_ready(bool replan_equivalent = false);
  [[nodiscard]] bool needs_forward_metadata_init() const noexcept;
  // Ordinary MLP-sync preparation, including a globally voted prefill bucket
  // and the late-layer row exchange (attn_backend and tp_cpu_group). Decode
  // graph/speculative callers own separate preparation.
  void prepare_mlp_sync_batch(const DpAttentionConfig&, std::int64_t seq_len_fill,
      const PackageKernels* kernels = nullptr, std::int64_t custom_max_bytes = 0,
      std::span<const std::int64_t> prefill_capture_buckets = {},
      bool prefill_graph_tolerates_sum_len = false,
      const AttentionBackend* attn_backend = nullptr,
      const TpCpuAllGather* tp_cpu_group = nullptr);
  void post_forward_mlp_sync_batch(LogitsProcessorOutput&);
  std::optional<std::int64_t> original_batch_size, original_num_tokens;
  std::optional<ForwardMode> original_forward_mode;
  // Linear attention retains decode semantics when MLP synchronization
  // presents these rows to full attention as one-token extends.
  [[nodiscard]] ForwardMode logical_forward_mode() const noexcept {
    if (original_forward_mode && is_decode(*original_forward_mode) && is_extend(forward_mode))
      return *original_forward_mode;
    return forward_mode;
  }

  at::Tensor input_ids_upload_source, input_ids_upload_result;
  std::int64_t input_ids_upload_version = 0;
};

} // namespace qvac_grid
