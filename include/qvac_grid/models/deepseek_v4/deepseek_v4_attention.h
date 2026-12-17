#pragma once

#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/models/deepseek_v4/deepseek_aot_ops.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_linear.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_model_config.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_request_cache.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_weights.h"
#include "qvac_grid/kernels/flash_mla_aot.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/utils/json.h"

#include <ATen/ATen.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid {

// Row limits up to which a captured attention forward runs its KV,
// compressor and indexer branches on side streams beside the query path.
// Every mode keeps 64 unless the package carries an "attention_stream_policy"
// data file, which may raise the TARGET_VERIFY limit (the same kernels on the
// same inputs, only concurrent).
struct DeepseekV4AttentionStreamPolicy {
  std::int64_t max_rows{64};
  std::int64_t target_verify_max_rows{64};
  bool allows(ForwardMode mode, std::int64_t rows) const {
    return rows > 0 && rows <= (mode == ForwardMode::TARGET_VERIFY
                                    ? target_verify_max_rows
                                    : max_rows);
  }
};
// Parses {"format_version": 1, "target_verify_max_rows": N} (N >= 64).
DeepseekV4AttentionStreamPolicy
deepseek_v4_parse_attention_stream_policy(const json::Value &policy);

struct DeepseekV4MqaPrepared {
  at::Tensor q_lora;
  at::Tensor q;
  at::Tensor kv_raw;
  at::Tensor kv;
};

// GPU-resident metadata shared by target verification, DSpark block decode,
// and CUDA-graph replay.  Tensor addresses stay stable during replay while
// their contents are refreshed for the current scheduler batch.
struct DSV4AttnMetadata {
  // Width one can mean ordinary decode or one-token target verification.
  ForwardMode forward_mode{ForwardMode::TARGET_VERIFY};
  std::int64_t page_size{256};
  std::int64_t batch_size{1};
  std::int64_t block_size{};
  std::int64_t graph_bucket{};
  std::int64_t c4_phase{};
  // Captured C128 attention needs a separate bucket before the first C128
  // boundary; -1 denotes a boundary-crossing batch that must run eagerly.
  std::int64_t c128_graph_regime{-1};
  at::Tensor prefix_lens;
  at::Tensor request_slots;
  at::Tensor positions_causal;
  at::Tensor seq_lens_causal;
  at::Tensor raw_out_loc;
  at::Tensor page_table;
  at::Tensor swa_out_cache_loc;
  at::Tensor swa_page_indices;
  at::Tensor swa_topk_lengths;
  at::Tensor c4_out_loc;
  at::Tensor c4_positions;
  at::Tensor c4_topk_lengths_raw;
  at::Tensor c4_topk_lengths_clamp1;
  at::Tensor c4_sparse_topk_lengths;
  at::Tensor c4_boundary_rows;
  at::Tensor c4_boundary_slots;
  at::Tensor c4_boundary_locations;
  at::Tensor c128_out_loc;
  at::Tensor c128_positions;
  at::Tensor c128_topk_lengths_raw;
  at::Tensor c128_page_indices;
  at::Tensor c128_topk_lengths_clamp1;
  // FlashMLA scheduling metadata is shared by every layer with the same
  // compression ratio, but it is valid for ONE forward only: it is recomputed
  // on every (graph-recorded) forward and the warm-up copies are discarded
  // before capture. refresh_dsv4_attn_metadata clears these fields so a
  // captured graph records the scheduler pass and a replay never reuses a
  // split plan computed for another sequence length.
  mutable at::Tensor c1_flashmla_scheduler_metadata;
  mutable at::Tensor c1_flashmla_num_splits;
  mutable at::Tensor c4_flashmla_scheduler_metadata;
  mutable at::Tensor c4_flashmla_num_splits;
  mutable at::Tensor c128_flashmla_scheduler_metadata;
  mutable at::Tensor c128_flashmla_num_splits;
  // DeepGEMM scheduling metadata for the paged C4
  // indexer. It is produced once per target invocation and reused by every
  // C4 layer.
  mutable at::Tensor c4_paged_mqa_metadata;
  // Top-K v2 routing plan, produced once per ForwardBatch and shared
  // by every C4 indexer layer.
  mutable at::Tensor c4_topk_v2_metadata;
  // Target verification is represented as a short paged EXTEND.
  // The two plans are built once per ForwardBatch and reused by all decoder
  // layers (including the C4 indexer compressor).
  mutable DeepseekCompressPrefillMetadata c4_verify_compress_metadata;
  mutable DeepseekCompressPrefillMetadata c128_verify_compress_metadata;
  mutable DeepseekCompressDecodeMetadata c4_decode_compress_metadata;
  mutable DeepseekCompressDecodeMetadata c128_decode_compress_metadata;

  void copy_(const DSV4AttnMetadata &other);
};

// Request-local views of the ForwardBatch metadata. These tensors are
// independent of layer weights. Their owner is recreated on every forward,
// including chunked prefill and reuse of a request slot.
struct DSV4PrefillIndexerChunk {
  at::Tensor context_lengths;
  at::Tensor physical_page_table;
  at::Tensor scheduler_metadata;
  at::Tensor paged_identity_table;
  at::Tensor nonpaged_identity_table;
};

struct DSV4PrefillRatioMetadata {
  at::Tensor compressed_locations;
  at::Tensor store_locations;
  at::Tensor swa_base;
  at::Tensor indices;
  at::Tensor topk_length;
};

// One compressed cache's place in a multi-request sparse-prefill workspace.
struct DSV4BatchedCompressedGather {
  std::int64_t count{};        // gathered rows, sum of seq_len / ratio
  std::int64_t max_per_request{};
  at::Tensor flat_locations;   // [count] int32 compressed-cache locations
  at::Tensor compressed_base;  // [requests] int32 workspace offsets
  at::Tensor swa_base;         // [requests] int32 workspace offsets
  // C128 combines once per forward (every block); C4 per layer.
  at::Tensor combined_indices;
  at::Tensor combined_lengths;
};

// Sparse-prefill chunk cache for a multi-request EXTEND: the request
// layout, the SWA gather and the compressed gathers are built at the first
// layer and shared by every later one; layers then run one launch per step
// for the whole batch. The workspace is [compressed regions][SWA regions],
// where request r's SWA region is its prefix tail followed by its extend
// rows, both gathered from the paged SWA pool.
struct DSV4BatchedSparsePrefill {
  std::int64_t requests{};
  std::int64_t tokens{};
  std::int64_t total_swa{};
  std::int64_t total_tail{};
  at::Tensor query_start_loc;  // [requests + 1] int32
  at::Tensor query_pos;        // [tokens] int32
  at::Tensor sequence_lengths; // [requests] int32
  at::Tensor gather_lengths;   // [requests] int32
  at::Tensor swa_offsets;      // [requests] int32, SWA-region offsets
  at::Tensor row_requests;     // [tokens] int64 request of each row
  at::Tensor chunk_locations;  // [tokens] int32 paged SWA locations
  // Prefix tails and the SWA-region rows they and the chunk rows fill.
  at::Tensor tail_locations;   // int32 paged SWA locations
  at::Tensor tail_rows;        // int64
  at::Tensor chunk_rows;       // int64, defined only with tails
  std::map<std::int64_t, DSV4BatchedCompressedGather> compressed;
  at::Tensor c0_indices;
  at::Tensor c0_lengths;
  // C4 indexer: per-row key ends and request page tables.
  at::Tensor c4_key_end;       // [tokens] int32
  at::Tensor c4_page_table;    // [tokens, pages] int32
  std::map<std::int64_t, DSV4PrefillIndexerChunk> c4_chunks;
  at::Tensor workspace;
};

// DSV4 metadata subset used by EXTEND/prefill.  The attention
// backend builds both compressor plans once before entering the model; C4 is
// shared by the core and indexer compressors across every matching layer.
struct DSV4PrefillMetadata {
  DeepseekCompressPrefillMetadata c4_compress_metadata;
  DeepseekCompressPrefillMetadata c128_compress_metadata;
  // Packed output locations, prepared before model execution as for
  // DSV4AttnMetadata. Fused stores read these before their PDL wait.
  at::Tensor c4_out_loc;
  at::Tensor c128_out_loc;
  mutable at::Tensor gathered_swa_locations;
  mutable at::Tensor query_start;
  // Each query row's absolute position, int32.
  mutable at::Tensor query_positions;
  mutable at::Tensor sequence_lengths;
  mutable at::Tensor gather_lengths;
  mutable at::Tensor compressed_base;
  mutable at::Tensor c4_key_end;
  mutable at::Tensor c4_page_table;
  mutable std::map<std::int64_t, DSV4PrefillRatioMetadata> ratios;
  mutable std::map<std::int64_t, DSV4PrefillIndexerChunk> c4_indexer_chunks;
  // --mem-fraction-static for the indexer's MQA-logits budget
  // (mqa_logits_utils); unset budgets 30 % of the device.
  std::optional<double> mem_fraction_static;
  // The MQA-logits budget: decided at the first C4 indexer of the forward
  // and shared by every later one; nullopt disables row chunking.
  mutable bool mqa_logits_budget_decided = false;
  mutable std::optional<std::int64_t> mqa_logits_budget_bytes;
  // Multi-request EXTEND layout, built by the first layer of the forward.
  mutable std::shared_ptr<DSV4BatchedSparsePrefill> batched;
};

// One row's slice of a ForwardBatch compressor launch. The batch plan is
// built once. The store indexes out_loc by the plan's full-batch ragged id,
// so the cache write happens once for the packed batch; rows only consume
// the already-written cache.
struct DeepseekPrefillCompressSlice {
  at::Tensor compressed;
  at::Tensor plan;
  at::Tensor index_compressed;
  at::Tensor index_plan;
  bool batch_stored = false;
};

// Request-owned rows of one MIXED sparse-prefill batch.
struct DeepseekV4MixedRow {
  DeepseekV4RequestAllocation request;
  std::int64_t offset{};
  std::int64_t length{};
  bool prefill{};
  std::optional<DSV4PrefillMetadata> prefill_metadata;
};

// The live forward behind a breakable prefill graph replay: the eager
// attention breaks run on these rows, planned on the host before the replay.
// One request's pooled prefill (`request` and `metadata`) or packed EXTEND
// rows.
// The executable model owns it at a stable address for the retained breaks.
struct DeepseekV4PrefillGraphLive {
  DeepseekV4TokenToKvPool *cache = nullptr;
  at::Tensor positions;
  std::int64_t tokens = 0;
  std::optional<DeepseekV4RequestAllocation> request;
  std::optional<DSV4PrefillMetadata> metadata;
  std::vector<DeepseekV4MixedRow> rows;
};

[[nodiscard]] DSV4AttnMetadata make_dsv4_attn_metadata(
    const DeepseekV4ModelConfig &config, const DeepseekV4TokenToKvPool &cache,
    const DeepseekV4RequestAllocation &request, std::int64_t prefix_length,
    std::int64_t query_tokens, std::int64_t graph_bucket);

[[nodiscard]] DSV4AttnMetadata make_dsv4_attn_metadata_batch(
    const DeepseekV4ModelConfig &config, const DeepseekV4TokenToKvPool &cache,
    const std::vector<DeepseekV4RequestAllocation> &requests,
    const std::vector<std::int64_t> &prefix_lengths, std::int64_t block_size);

// The same window metadata from device request slots and prefix lengths
// ([batch] int64), with no host values: shapes only, filled on the device by
// refresh_dsv4_attn_metadata, so it can be built inside a captured forward
// (init_forward_metadata_in_graph).
[[nodiscard]] DSV4AttnMetadata make_dsv4_attn_metadata_slots(
    const DeepseekV4ModelConfig &config, const DeepseekV4TokenToKvPool &cache,
    const at::Tensor &request_slots, const at::Tensor &prefix_lengths,
    std::int64_t block_size);

// Refresh the raw DSV4 metadata in-place. All output addresses stay
// stable, so this function is safe to capture once per request batch bucket.
// Drops the per-forward FlashMLA schedule and paged-MQA plan so the next
// forward recomputes them (used to discard the CUDA-graph warm-up copies).
void reset_dsv4_flashmla_schedule(DSV4AttnMetadata &metadata);

void refresh_dsv4_attn_metadata(DeepseekAotOps &ops,
                                const DeepseekV4ModelConfig &config,
                                const DeepseekV4TokenToKvPool &cache,
                                DSV4AttnMetadata &metadata);

// DeepSeek V4 MQA attention: the projection and main Q/K normalization
// boundary. Cache/index/compressor ownership is
// deliberately supplied by the attention backend rather than this module.
class DeepseekV4MqaAttention final {
public:
  DeepseekV4MqaAttention(DeepseekV4Weights &weights,
                         const DeepseekV4ModelConfig &config,
                         DeepseekAotOps &ops, DeepGemmAot &deep_gemm,
                         FlashMlaAot &flash_mla, std::int64_t layer_id,
                         std::int64_t tensor_parallel_rank,
                         std::int64_t tensor_parallel_size,
                         at::Tensor shared_freqs = {});
  DeepseekV4MqaAttention(DeepseekV4Weights &weights,
                         const DeepseekV4ModelConfig &config,
                         DeepseekAotOps &ops, DeepGemmAot &deep_gemm,
                         FlashMlaAot &flash_mla, std::string parameter_prefix,
                         std::int64_t cache_layer_id,
                         std::int64_t tensor_parallel_rank,
                         std::int64_t tensor_parallel_size, bool dspark_cache,
                         at::Tensor shared_freqs = {});
  ~DeepseekV4MqaAttention();

  // compute_kv materializes the bf16 normed/roped KV view (kv).  The
  // forward paths store KV through the fused kv_norm_rope_store kernel from
  // kv_raw and never read it, so they pass false.
  [[nodiscard]] DeepseekV4MqaPrepared prepare(const at::Tensor &input,
                                              const at::Tensor &positions,
                                              bool pad_prefill_query = false,
                                              bool compute_kv = true) const;
  // Rank-local sparse-prefill attention followed by inverse RoPE,
  // grouped wo_a absorb, and the row-parallel wo_b contribution. The caller
  // performs the TP all-reduce on the returned tensor.
  [[nodiscard]] at::Tensor forward_prefill(const at::Tensor &input,
                                           const at::Tensor &positions) const;
  [[nodiscard]] at::Tensor
  forward_prefill(const at::Tensor &input, const at::Tensor &positions,
                  DeepseekV4TokenToKvPool &cache,
                  const DeepseekV4RequestAllocation &request,
                  const DSV4PrefillMetadata &metadata) const;
  [[nodiscard]] at::Tensor
  forward_mixed(const at::Tensor &input, const at::Tensor &positions,
                DeepseekV4TokenToKvPool &cache,
                const std::vector<DeepseekV4MixedRow> &rows) const;
  // Under a breakable prefill graph: the projections, the C4 indexer query and
  // the output projection run on the bucket's rows inside the graph; the KV
  // store, compressors, indexer and sparse attention run in an eager break on
  // `live`'s rows, through the same functions as the eager forward_prefill /
  // forward_mixed.
  [[nodiscard]] at::Tensor
  forward_prefill_graph(const at::Tensor &input, const at::Tensor &positions,
                        const DeepseekV4PrefillGraphLive &live) const;
  [[nodiscard]] at::Tensor forward_decode(const at::Tensor &input,
                                          const at::Tensor &positions) const;
  [[nodiscard]] at::Tensor
  forward_decode(const at::Tensor &input, const at::Tensor &positions,
                 DeepseekV4TokenToKvPool &cache,
                 const DeepseekV4RequestAllocation &request) const;
  [[nodiscard]] at::Tensor
  forward_verify(const at::Tensor &input, const DSV4AttnMetadata &metadata,
                 DeepseekV4TokenToKvPool &cache,
                 const DeepseekV4RequestAllocation &request) const;
  [[nodiscard]] at::Tensor forward_verify(
      const at::Tensor &input, const DSV4AttnMetadata &metadata,
      DeepseekV4TokenToKvPool &cache,
      const std::vector<DeepseekV4RequestAllocation> &requests) const;
  [[nodiscard]] at::Tensor
  forward_dspark_block(const at::Tensor &input,
                       const DSV4AttnMetadata &metadata) const;
  [[nodiscard]] at::Tensor forward_dspark_block(
      const at::Tensor &input, const DSV4AttnMetadata &metadata,
      DeepseekV4TokenToKvPool &cache,
      const std::vector<DeepseekV4RequestAllocation> &requests) const;
  void reserve_single_request_cache(std::int64_t max_total_tokens) const;
  void inject_target_hidden(const at::Tensor &input,
                            const at::Tensor &positions) const;
  void inject_target_hidden_graph(const at::Tensor &input,
                                  const at::Tensor &positions,
                                  const at::Tensor &commit_lens) const;
  void inject_target_hidden(const at::Tensor &input,
                            const at::Tensor &positions,
                            DeepseekV4TokenToKvPool &cache,
                            const DeepseekV4RequestAllocation &request) const;
  void inject_target_hidden_graph(
      const at::Tensor &input, const DSV4AttnMetadata &metadata,
      const at::Tensor &commit_lens, DeepseekV4TokenToKvPool &cache,
      const std::vector<DeepseekV4RequestAllocation> &requests) const;
  void inject_target_kv_graph(
      const at::Tensor &kv, const DSV4AttnMetadata &metadata,
      const at::Tensor &commit_lens, DeepseekV4TokenToKvPool &cache,
      const std::vector<DeepseekV4RequestAllocation> &requests) const;
  void truncate_single_request_cache(std::int64_t sequence_length) const;
  void set_single_request_cache_length(std::int64_t sequence_length) const;
  [[nodiscard]] const at::Tensor &freqs_real() const noexcept {
    return freqs_real_;
  }
  // DSparkAttention.wkv (kv_proj_only), which CommitKvProj stacks across
  // the draft stages; DSpark draft layers only.
  [[nodiscard]] const ReplicatedLinear &wkv() const;

private:
  std::vector<at::Tensor> sparse_prefill(
      const at::Tensor&, const at::Tensor&, const at::Tensor&, double,
      std::int64_t, const at::Tensor&, const at::Tensor&) const;
  FlashMlaSparseDecodeResult sparse_decode(
      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, std::int64_t, double,
      ForwardMode mode = ForwardMode::DECODE) const;
  struct SparsePrefillPlan {
    at::Tensor query;
    at::Tensor key_value;
    at::Tensor indices;
    at::Tensor topk_length;
  };
  [[nodiscard]] DeepseekIndexerQuery prepare_indexer_query(
      const at::Tensor &input, const at::Tensor &q_lora,
      const at::Tensor &positions) const;
  [[nodiscard]] at::Tensor rms_norm(const at::Tensor &input,
                                    const at::Tensor &weight) const;
  [[nodiscard]] at::Tensor
  project_attention_output(at::Tensor output,
                           const at::Tensor &positions) const;
  // forward_mixed's attention after the projections: the rank-local sparse
  // attention [tokens, local heads, head_dim], before the output projection.
  [[nodiscard]] at::Tensor forward_mixed_attention(
      const at::Tensor &input, const at::Tensor &positions,
      DeepseekV4TokenToKvPool &cache,
      const std::vector<DeepseekV4MixedRow> &rows,
      const DeepseekV4MqaPrepared &prepared_batch,
      const DeepseekIndexerQuery &prepared_indexer_batch) const;
  // forward_mixed for several prefill rows: batched sparse prefill (one
  // launch per step for the whole batch). Returns the
  // rank-local attention before the output projection.
  [[nodiscard]] at::Tensor forward_mixed_batched(
      const at::Tensor &input, const at::Tensor &positions,
      DeepseekV4TokenToKvPool &cache,
      const std::vector<DeepseekV4MixedRow> &rows,
      const DeepseekV4MqaPrepared &prepared,
      const DeepseekIndexerQuery &indexer_query) const;
  // With `local_attention_out`, stores the rank-local attention there and
  // returns no tensor (the caller projects it).
  [[nodiscard]] at::Tensor forward_prefill_impl(
      const at::Tensor &input, const at::Tensor &positions,
      DeepseekV4TokenToKvPool *cache,
      const DeepseekV4RequestAllocation *request,
      const DSV4PrefillMetadata *metadata = nullptr,
      SparsePrefillPlan *deferred = nullptr,
      const DeepseekV4MqaPrepared *prepared_override = nullptr,
      bool single_request = true,
      const DeepseekPrefillCompressSlice *compress_slice = nullptr,
      const DeepseekIndexerQuery *indexer_query_override = nullptr,
      at::Tensor *local_attention_out = nullptr) const;
  void prefill_graph_attention(const std::vector<at::Tensor> &bucket,
                               const DeepseekV4PrefillGraphLive &live) const;
  [[nodiscard]] at::Tensor
  forward_decode_impl(const at::Tensor &input, const at::Tensor &positions,
                      DeepseekV4TokenToKvPool *cache,
                      const DeepseekV4RequestAllocation *request) const;
  [[nodiscard]] at::Tensor forward_block_impl(
      const at::Tensor &input, const DSV4AttnMetadata &metadata,
      DeepseekV4TokenToKvPool *cache,
      const std::vector<DeepseekV4RequestAllocation> *requests) const;

  struct SingleRequestState {
    std::int64_t capacity{};
    std::int64_t sequence_length{};
    at::Tensor swa_cache;
    at::Tensor compressed_cache;
    at::Tensor compressor_state;
    at::Tensor index_cache;
    at::Tensor index_compressor_state;
    at::Tensor index_keys_fp8;
    at::Tensor index_key_scale;
    at::Tensor flashmla_scheduler_metadata;
    at::Tensor flashmla_num_splits;
    // Top-K v2 routing plan for the one-token decode row
    // (plan_topk_v2(c4_seq_lens)). Cached here so
    // decode does not allocate a {2, 2} plan buffer on every step; it is
    // rewritten by plan_topk_v2 before each use.
    at::Tensor topk_v2_metadata;
  };

  const DeepseekV4ModelConfig *config_{};
  DeepseekAotOps *ops_{};
  DeepGemmAot *deep_gemm_{};
  FlashMlaAot *flash_mla_{};
  std::int64_t layer_id_{};
  bool dspark_cache_{};
  std::int64_t local_heads_{};
  // MQALayer's projections (deepseek_v4_linear.h). Every layer runs the
  // fused wqkv_a (SGLANG_OPT_FUSE_WQA_WKV); DSpark draft layers also keep
  // wkv for the target-hidden KV injection and CommitKvProj.
  std::unique_ptr<ReplicatedLinear> wqkv_a_;
  std::unique_ptr<ReplicatedLinear> wkv_;
  std::unique_ptr<ColumnParallelLinear> wq_b_;
  std::unique_ptr<RowParallelLinear> wo_b_;
  // The indexer's wq_b and weights_proj (unquantized).
  std::unique_ptr<ReplicatedLinear> indexer_wq_b_;
  std::unique_ptr<ReplicatedLinear> indexer_weights_proj_;
  const at::Tensor *q_norm_weight_{};
  const at::Tensor *kv_norm_weight_{};
  const at::Tensor *wo_a_weight_{};
  const at::Tensor *wo_a_scale_{};
  at::Tensor compressor_wkv_gate_;
  at::Tensor compressor_ape_;
  at::Tensor compressor_norm_weight_;
  at::Tensor indexer_compressor_wkv_gate_;
  at::Tensor indexer_compressor_ape_;
  at::Tensor indexer_compressor_norm_weight_;
  at::Tensor attention_sink_padded_;
  std::int64_t compress_ratio_{};
  at::Tensor attention_sink_;
  at::Tensor freqs_real_;
  int device_index_{-1};
  DeepseekV4AttentionStreamPolicy stream_policy_;
  cudaEvent_t multi_stream_ready_{nullptr};
  cudaEvent_t qkv_a_ready_{nullptr};
  cudaEvent_t q_lora_ready_{nullptr};
  cudaEvent_t indexer_ready_{nullptr};
  cudaEvent_t indexer_weights_ready_{nullptr};
  cudaEvent_t indexer_query_done_{nullptr};
  cudaEvent_t kv_done_{nullptr};
  cudaEvent_t compressor_done_{nullptr};
  cudaEvent_t indexer_done_{nullptr};
  mutable SingleRequestState state_;
};

} // namespace qvac_grid
