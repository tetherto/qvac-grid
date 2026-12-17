#pragma once
#include "qvac_grid/models/qwen4_exp/qwen_model_config.h"
#include "qvac_grid/models/qwen4_exp/qwen4_exp_weight_loader.h"

#include "qvac_grid/model_executor/forward_batch.h"

#include <ATen/ATen.h>
#include "qvac_grid/layers/attention/qsa_extend_plan.h"
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/layers/radix_attention.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_full_attention_prepare.h"
#include "qvac_grid/models/qwen4_exp/qwen_qsa_indexer.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"

namespace qvac_grid {

class PackageKernels;
struct QwenPrefillBatch;
struct QsaPackedScratch;

// Stateful tensor-parallel Qwen4Exp full-attention decode with QSA selection.
// Index preparation, key compression, and radix top-k are packaged AOT kernels;
// sparse GQA uses the packaged FlashAttention C++ entrypoint.
class QwenQsaAttentionDecode final {
public:
  QwenQsaAttentionDecode(
      TorchCheckpoint &checkpoint, const QwenModelConfig &config, std::string prefix,
      std::string qsa_aot_module, const at::Device &device,
      std::int64_t tensor_parallel_rank, std::int64_t tensor_parallel_size,
      std::int64_t state_slots, std::int64_t max_sequence_length,
      std::string flash_attention_ops = {},
      std::shared_ptr<PagedAttentionKvPool> kv_pool = nullptr,
      bool defer_kv_pool = false, std::int64_t layer_id = 0,
      ModelWeights *weights = nullptr, std::int64_t verify_width = 1);
  ~QwenQsaAttentionDecode();

  void register_kv_pool(std::shared_ptr<PagedAttentionKvPool> kv_pool);
  void bind_kv_pool_storage();

  QwenQsaAttentionDecode(const QwenQsaAttentionDecode &) = delete;
  QwenQsaAttentionDecode &operator=(const QwenQsaAttentionDecode &) = delete;

  [[nodiscard]] at::Tensor forward_breakable_prefill(
      const at::Tensor &hidden, const at::Tensor &positions,
      const QwenPrefillBatch &batch, std::size_t rank);
  void release_prefill_bridges() { prefill_topk_bridges_.clear(); }

  void reset_state();
  void prepare_sequence(std::int64_t state_slot, std::int64_t prefix_length);
  void seed_prefix(const at::Tensor &hidden_states, const at::Tensor &positions,
                   std::int64_t state_slot);
  [[nodiscard]] at::Tensor forward_prefill(const at::Tensor &hidden_states,
                                           const at::Tensor &positions,
                                           std::int64_t state_slot);
  [[nodiscard]] at::Tensor
  forward_prefill_packed(const at::Tensor &hidden_states,
                         const at::Tensor &positions,
                         const std::vector<std::int32_t> &start_locs,
                         const std::vector<std::int32_t> &sequence_lens,
                         const std::vector<std::int64_t> &state_slots,
                         std::int64_t num_prefill_sequences = -1);
  [[nodiscard]] at::Tensor
  forward(const at::Tensor &hidden_states, const at::Tensor &positions,
          const at::Tensor &state_indices,
          const QwenQsaDecodeGraphMetadata *graph_metadata = nullptr,
          const at::Tensor &reused_selected_tokens = at::Tensor(),
          ForwardMode forward_mode = ForwardMode::DECODE);

  [[nodiscard]] const at::Tensor &last_selected_tokens() const;
  [[nodiscard]] const at::Tensor &key_cache() const;
  [[nodiscard]] const at::Tensor &value_cache() const;
  [[nodiscard]] const at::Tensor &graph_packed_key() const;
  // The multi-row compact-KV scratch (key half). Layers bound to the same
  // paged KV pool share it.
  [[nodiscard]] const at::Tensor &batch_packed_key() const;
  [[nodiscard]] const at::Tensor &graph_valid_counts() const;
  [[nodiscard]] const at::Tensor &graph_cu_key() const;
  [[nodiscard]] const at::Tensor &graph_indexer_raw_key_cache() const;
  [[nodiscard]] const at::Tensor &graph_indexer_rope_position_cache() const;
  [[nodiscard]] const at::Tensor &graph_indexer_compressed_key_cache() const;

private:
  void bind_compact_token_table(const at::Tensor &table);
  friend class QsaAttnBackend;
  at::Tensor dispatch_attention(const QwenPreparedQkv&, const struct QsaForwardArgs&);
  [[nodiscard]] at::Tensor attend_prefill_packed(
      const QwenPreparedQkv &qkv, const at::Tensor &positions,
      const std::vector<std::int32_t> &start_locs,
      const std::vector<std::int32_t> &sequence_lens,
      const std::vector<std::int64_t> &state_slots,
      const at::Tensor &selected_tokens, QsaExtendPlan* plan = nullptr);
  std::vector<at::Tensor> prefill_topk_bridges_;
  void allocate_request_workspace();

  // FlashAttention-4 varlen decode over `rows` packed requests, choosing the
  // tile-cumsum variant above FA4's BIN_BATCH_SEARCH_THRESH rows as FA4 does.
  void run_fa4_decode(const at::Tensor &queries, const at::Tensor &packed_key,
                      const at::Tensor &packed_value, at::Tensor &out,
                      const at::Tensor &cu_query, const at::Tensor &cu_key,
                      std::int64_t rows) const;
  // --enable-split-k-qsa-decode: `rows` query rows attend to their selected
  // tokens (last_selected_tokens_, the first valid_counts[row] columns that
  // are below sequence_lengths[row]) read in place through the request's
  // token table, split over the selection; the merge applies sigmoid(gates).
  // Returns the gated output [rows, query heads, head_dim].
  [[nodiscard]] at::Tensor run_split_k_decode(const at::Tensor &queries, const at::Tensor &gates,
                                              const at::Tensor &request_indices,
                                              const at::Tensor &sequence_lengths,
                                              const at::Tensor &valid_counts, std::int64_t rows,
                                              CUstream stream) const;
  // Splits of the selection for a batch of `rows` query rows: enough programs
  // for two per multiprocessor, each covering at least kSplitMinChunk tokens.
  [[nodiscard]] std::int64_t split_k_splits(std::int64_t rows) const;
  void store_graph_kv(const at::Tensor &key, const at::Tensor &value,
                      const at::Tensor &cache_position,
                      const at::Tensor &state_indices,
                      const at::Tensor &physical_locations = at::Tensor());
  [[nodiscard]] at::Tensor
  gather_graph_key(const at::Tensor &state_indices,
                   const at::Tensor &logical_positions) const;
  [[nodiscard]] at::Tensor
  gather_graph_value(const at::Tensor &state_indices,
                     const at::Tensor &logical_positions) const;
  void store_paged_kv(const at::Tensor &key, const at::Tensor &value,
                      std::int64_t state_slot,
                      const at::Tensor &logical_positions);
  [[nodiscard]] at::Tensor
  gather_paged_key(std::int64_t state_slot,
                   const at::Tensor &logical_positions) const;
  [[nodiscard]] at::Tensor
  gather_paged_value(std::int64_t state_slot,
                     const at::Tensor &logical_positions) const;

  QwenModelConfig config_;
  QwenFullAttentionPrepare prepare_;
  std::int64_t layer_id_;
  std::unique_ptr<QwenQsaIndexer> indexer_;
  at::Device device_;
  std::int64_t local_query_heads_;
  std::int64_t local_query_width_;
  // KV heads of this rank: the KV cache's heads dimension.
  std::int64_t local_kv_heads_;
  std::int64_t max_sequence_length_;
  std::int64_t state_slots_;
  std::int64_t row_capacity_ = 0;
  std::int64_t verify_width_ = 1;
  std::int64_t selected_token_capacity_ = 0;
  std::int64_t single_sequence_position_{0};
  std::vector<std::int64_t> state_lengths_;
  std::shared_ptr<PagedAttentionKvPool> kv_pool_;
  std::size_t kv_layer_ = 0;
  std::unique_ptr<FlashAttentionOps> flash_attention_;
  // The package's kernels, resolved once when the QSA AOT module is present.
  PackageKernels *kernels_{nullptr};
  // The module-name prefix, for debug_tensor_dump.
  std::string dump_prefix_;
  // Triton kernels the package compiles at run time; set when the QSA AOT
  // module is present (sparse prefill and sigmoid-mul only at TP=2).
  bool sparse_prefill_available_{false};
  bool sparse_chunk_prefill_available_{false};
  // _fa2_valid_counts, _fa2_prefix_sum and _compact_kv.
  bool compact_kv_available_{false};
  bool sigmoid_mul_available_{false};
  bool split_k_decode_{false};
  std::int64_t sm_count_{0};
  void *fa4_forward_{nullptr};
  std::string fa4_entry_;
  // FA4's per-CTA V-descriptor workspace ([CTAs, 16] int64), sized for
  // row_capacity_ rows before graph capture.
  at::Tensor fa4_tensormap_workspace_;
  // Above FA4's BIN_BATCH_SEARCH_THRESH rows: the variant taking a tile
  // cumsum, FA4's tile_cumsum kernel and its [row_capacity_ + 1] int32
  // output, allocated before graph capture.
  void *fa4_forward_tile_cumsum_{nullptr};
  void *fa4_tile_cumsum_{nullptr};
  at::Tensor fa4_cu_total_m_blocks_;
  void *store_kv_{nullptr};
  std::shared_ptr<c10::cuda::CUDAStream> indexer_stream_;
  cudaEvent_t indexer_input_ready_{nullptr};
  cudaEvent_t indexer_done_{nullptr};
  std::shared_ptr<RowParallelLinear> o_proj_;
  at::Tensor key_cache_;
  at::Tensor value_cache_;
  at::Tensor last_selected_tokens_;
  at::Tensor graph_cu_query_;
  at::Tensor graph_cu_key_;
  at::Tensor graph_valid_counts_;
  at::Tensor graph_sequence_lengths_;
  at::Tensor graph_req_to_token_source_;
  at::Tensor graph_req_to_token_;
  at::Tensor graph_req_indices_;
  at::Tensor graph_packed_key_;
  at::Tensor graph_packed_value_;
  at::Tensor batch_cu_query_;
  at::Tensor batch_cu_key_;
  at::Tensor batch_valid_counts_;
  at::Tensor batch_sequence_lengths_;
  // Views of packed_scratch_, which every layer of one paged KV pool shares.
  at::Tensor batch_packed_key_;
  at::Tensor batch_packed_value_;
  std::shared_ptr<const QsaPackedScratch> packed_scratch_;
};

} // namespace qvac_grid
