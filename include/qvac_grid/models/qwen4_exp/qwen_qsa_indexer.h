#pragma once
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include <ATen/ATen.h>
#include "qvac_grid/layers/attention/qsa_extend_plan.h"

#include <cstdint>
#include <memory>
#include <map>
#include <string>
#include <vector>

#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include "qvac_grid/kernels/triton_cubin.h"

namespace qvac_grid {

class PackageKernels;

// Decode-length arithmetic is request metadata, not layer state.  Build it
// once per rank and share the stable-address tensors across all QSA layers in
// a CUDA graph.
struct QwenQsaDecodeGraphMetadata {
  at::Tensor base_sequence_lengths;
  at::Tensor logical_positions;
  at::Tensor sequence_lengths;
  at::Tensor prefix_lengths;
  at::Tensor row_request_indices;
  at::Tensor completed_groups;
  at::Tensor group_indices;
  at::Tensor group_locations;
  at::Tensor raw_cache_locations;
  at::Tensor raw_group_locations;
  at::Tensor kv_cache_locations;
  at::Tensor compressed_write_locations;
  at::Tensor compressed_page_table;
  at::Tensor pending_state_slots;
  at::Tensor pending_ring_locations;
  at::Tensor group_eligible;
  at::Tensor valid_tokens;
  at::Tensor cu_seqlens_q;
  at::Tensor cu_seqlens_k;
};

[[nodiscard]] QwenQsaDecodeGraphMetadata
make_qsa_decode_graph_metadata(const at::Tensor &positions);

// Launches the CUDA-graph metadata kernels for one rank; the kernel package
// compiles their Triton specializations at run time.
class QwenQsaGraphMetadataBuilder final {
public:
  QwenQsaGraphMetadataBuilder(std::shared_ptr<PagedAttentionKvPool> kv_pool,
                              const at::Device &device);

  // DECODE (launch_graph_metadata MODE=0): one row per request, each
  // decoding the token at positions[0]. Padding rows carry position 0 and
  // the reserved request slot 0.
  [[nodiscard]] QwenQsaDecodeGraphMetadata
  decode(const at::Tensor &positions, const at::Tensor &request_indices) const;

  [[nodiscard]] QwenQsaDecodeGraphMetadata
  target_verify(const at::Tensor &positions,
                const at::Tensor &request_indices) const;

private:
  // _qsa_graph_row_metadata_kernel, which for DECODE (mode 0) and
  // TARGET_VERIFY (mode 1) also builds the row layout from the `batch`
  // requests' base lengths, plus the full-KV store location consumed by every
  // builder-backed paged graph. Fallback-only group tensors stay undefined.
  void fill_row_metadata(QwenQsaDecodeGraphMetadata &metadata,
                         const at::Tensor &request_indices, std::int64_t rows,
                         std::int64_t batch, std::int64_t extend_len,
                         std::int64_t mode) const;

  std::shared_ptr<PagedAttentionKvPool> kv_pool_;
  at::Device device_;
  PackageKernels *kernels_{nullptr};
};

// Stateful Qwen4Exp QSA indexer for decode. The production mode invokes the
// fused Q-prep/K-compress module built AOT for SM90a. Passing an empty module
// path selects the independent LibTorch reference used by the validation
// executable.
class QwenQsaIndexer final {
public:
  QwenQsaIndexer(TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix,
                 std::string aot_module, const at::Device &device,
                 std::int64_t state_slots, std::int64_t max_sequence_length,
                 std::shared_ptr<PagedAttentionKvPool> kv_pool = nullptr,
                 std::size_t kv_layer = 0, bool defer_kv_pool = false,
                 ModelWeights *weights = nullptr, std::int64_t verify_width = 1);
  ~QwenQsaIndexer();

  QwenQsaIndexer(const QwenQsaIndexer &) = delete;
  QwenQsaIndexer &operator=(const QwenQsaIndexer &) = delete;

  void register_kv_pool(std::shared_ptr<PagedAttentionKvPool> kv_pool,
                        std::size_t kv_layer);
  void bind_kv_pool_storage();

  void reset_state();
  void prepare_sequence(std::int64_t state_slot, std::int64_t prefix_length);

  // Populate a single sequence's index state for contiguous positions that
  // start at zero. This is the cache-fill half of prefill; it deliberately
  // avoids materializing the quadratic full-attention result in the smoke.
  void seed_prefix(const at::Tensor &hidden_states, const at::Tensor &positions,
                   std::int64_t state_slot);

  // Select the causal sparse-attention token set for every row of a
  // single-sequence prompt after seed_prefix(). The result is the fixed-width
  // [tokens, 2051] int32 layout consumed by sparse GQA prefill.
  [[nodiscard]] at::Tensor select_prefill(const at::Tensor &positions,
                                          std::int64_t state_slot);

  // Project, store, compress, and select every request-major packed prompt in
  // one batch. start_locs must describe a gap-free partition of the token
  // rows; selected indices remain logical and request-relative.
  [[nodiscard]] at::Tensor
  forward_prefill_packed(const at::Tensor &hidden_states,
                         const at::Tensor &positions,
                         const std::vector<std::int32_t> &start_locs,
                         const std::vector<std::int32_t> &sequence_lens,
                         const std::vector<std::int64_t> &state_slots,
                         QsaExtendPlan* plan = nullptr);
  [[nodiscard]] bool packed_prefill_available() const noexcept;

  // Store the current token, compress a newly completed four-token group, and
  // return fixed-width logical token indices [batch, 2051].
  [[nodiscard]] at::Tensor select_decode(const at::Tensor &hidden_states,
                                         const at::Tensor &positions,
                                         const at::Tensor &state_indices);

  // Fixed-shape, GPU-position-driven decode used while recording a CUDA
  // graph. The returned indices always have width 2051; last_valid_tokens()
  // tells FlashAttention how many leading entries are live.
  [[nodiscard]] at::Tensor
  select_decode_graph(const at::Tensor &hidden_states,
                      const at::Tensor &positions,
                      const at::Tensor &state_indices,
                      const QwenQsaDecodeGraphMetadata &metadata);

  [[nodiscard]] const at::Tensor &last_query() const;
  [[nodiscard]] const at::Tensor &raw_key_cache() const;
  [[nodiscard]] const at::Tensor &rope_position_cache() const;
  [[nodiscard]] const at::Tensor &compressed_key_cache() const;
  [[nodiscard]] const at::Tensor &last_valid_tokens() const;

private:
  [[nodiscard]] at::Tensor project_qk(const at::Tensor &hidden_states) const;
  [[nodiscard]] at::Tensor prepare_and_store(const at::Tensor &qk,
                                             const at::Tensor &positions,
                                             const at::Tensor &cache_locs,
                                             std::int64_t query_heads);
  void compress_groups(const at::Tensor &group_locs,
                       const at::Tensor &write_locs);
  void compress_groups_from_source(const at::Tensor &source_keys,
                                   const at::Tensor &source_rope,
                                   const at::Tensor &group_locs,
                                   const at::Tensor &write_locs);
  void compress_groups_decode_batch(const at::Tensor &group_locs,
                                    const at::Tensor &write_locs,
                                    const at::Tensor &eligible);
  [[nodiscard]] at::Tensor select_blocks(const at::Tensor &scores,
                                         std::int64_t count);
  [[nodiscard]] at::Tensor select_blocks_graph(const at::Tensor &scores,
                                               const at::Tensor &length);
  [[nodiscard]] at::Tensor
  select_blocks_decode_batch(const at::Tensor &scores,
                             const at::Tensor &lengths);
  [[nodiscard]] at::Tensor select_blocks_prefill(const at::Tensor &scores,
                                                 const at::Tensor &row_starts,
                                                 const at::Tensor &row_ends);
  [[nodiscard]] at::Tensor select_prefill_rows(
      const at::Tensor &query, const at::Tensor &positions,
      const at::Tensor &query_sequence_ids,
      const at::Tensor &sequence_lengths, const at::Tensor &compressed_keys);
  [[nodiscard]] at::Tensor gemma_norm(const at::Tensor &input,
                                      const at::Tensor &weight) const;
  [[nodiscard]] at::Tensor apply_rope(const at::Tensor &input,
                                      const at::Tensor &positions) const;
  [[nodiscard]] at::Tensor raw_locations(const at::Tensor &state_slots,
                                         const at::Tensor &positions) const;
  void allocate_request_workspace();

  QwenModelConfig config_;
  std::int64_t rotary_dim_, block_topk_, final_topk_, prefill_block_q_, decode_kernel_heads_;
  at::Device device_;
  std::int64_t state_slots_;
  std::int64_t max_sequence_length_;
  std::int64_t compressed_slots_per_state_;
  std::int64_t single_sequence_position_{0};
  std::vector<std::int64_t> state_lengths_;
  std::shared_ptr<PagedAttentionKvPool> kv_pool_;
  std::size_t kv_layer_ = 0;
  bool deferred_kv_pool_ = false;
  std::shared_ptr<ReplicatedLinear> index_qk_proj_;
  std::string dump_prefix_;  // module name, for debug_tensor_dump
  at::Tensor q_norm_weight_;
  at::Tensor k_norm_weight_;
  at::Tensor cos_sin_cache_;
  at::Tensor axis_map_;
  at::Tensor raw_key_cache_;
  at::Tensor rope_position_cache_;
  at::Tensor compressed_key_cache_;
  at::Tensor graph_expanded_indices_;
  at::Tensor graph_page_table_source_;
  at::Tensor graph_page_table_;
  at::Tensor graph_group_positions_;
  at::Tensor graph_context_lengths_;
  at::Tensor graph_logits_;
  std::int64_t graph_row_capacity_ = 0;
  std::int64_t verify_width_ = 1;
  at::Tensor batch_padded_query_;
  at::Tensor batch_page_table_;
  at::Tensor batch_logits_;
  at::Tensor batch_expanded_indices_;
  at::Tensor batch_compressed_keys_;
  at::Tensor last_query_;
  at::Tensor last_valid_tokens_;
  // The package's kernels, with the AOT module (reference mode: null).
  PackageKernels *kernels_{nullptr};
  std::map<int, const TritonCubin *> mqa_decode_cubins_;
  int mqa_decode_sms_ = 0;
  const TritonCubin *mqa_prefill_cubin_ = nullptr;
  const TritonCubin *mqa_mask_cubin_ = nullptr;
  void *module_{nullptr};
  void *q_prep_{nullptr};
  void *k_compress_{nullptr};
  void *fast_topk_{nullptr};
  // FlashInfer deterministic ragged selection and persistent scratch.
  void *deterministic_topk_{nullptr};
  at::Tensor topk_row_states_;
  void select_blocks_deterministic(const at::Tensor& scores, const at::Tensor& starts,
                                   const at::Tensor& lengths, at::Tensor& indices);
};

} // namespace qvac_grid
