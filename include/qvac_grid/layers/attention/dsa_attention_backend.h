#pragma once

#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/layers/attention/attention_registry.h"
#include "qvac_grid/layers/attention/dsa_kpool_plan.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/layers/attention/flashinfer_sparse_mla.h"
#include "qvac_grid/mem_cache/request_to_token_pool.h"
#include "qvac_grid/layers/attention/trtllm_sparse_mla.h"
#include "qvac_grid/layers/attention/trtllm_ragged_attention.h"

#include <map>
#include <tuple>

namespace qvac_grid {
class PackageKernels;
class TopkV2Ops;
struct DsaSpecInput : AttentionSpecInput {
  std::int64_t draft_token_num = 0;
  // EAGLE v2's num_accept_tokens, including the bonus token. Used only for
  // DRAFT_EXTEND_V2; verify writes every candidate.
  at::Tensor num_accept_tokens;
  std::int64_t uniform_verify_tokens() const override { return draft_token_num; }
};
// EAGLE projects every eager draft-extend row. Its graph bakes in one
// selected row per request in the captured DP counts.
struct DsaDraftInput final : DsaSpecInput {
  bool is_draft_input() const noexcept override { return true; }
  std::int64_t num_tokens_per_req() const noexcept override {
    return draft_token_num > 0 ? draft_token_num : 1;
  }
};
// The draft_token_num of any verify input (EAGLE, DFLASH); DRAFT_EXTEND_V2
// also needs DsaSpecInput's accepted counts. Zero for ordinary batches.
std::int64_t dsa_speculative_width(const ForwardBatch&);
struct DsaIndexerMetadata final : IndexerMetadata {
  at::Tensor page_table_1, real_page_table, pooled_real_page_table, pooled_seq_lens, query_to_batch;
  at::Tensor seq_lens_int32, expanded_seq_lens, pooled_context_lens;
  at::Tensor extend_cu_seqlens_q;
  at::Tensor pooled_schedule, pooled_topk_plan, ragged_key, ragged_scale;
  // Unpooled (index_kpool == 1) extend: _cal_indexer_k_start_end's per-token
  // [k_start, k_end) window into the request-concatenated index keys, the
  // ragged key row count (sum of seq_lens) and the largest sequence.
  at::Tensor k_start, k_end;
  std::int64_t ragged_k_rows = 0, max_seq_len = 0;
  KPoolCpuPlan extend_plan;
  std::optional<KPoolExtendPlan> device_extend_plan;
  std::optional<KPoolWritePlan> write_plan;
};
struct DsaAttentionMetadata final : AttentionMetadata {
  at::Tensor expanded_seq_lens, cache_seqlens_int32, cu_seqlens_q, cu_seqlens_k;
  // Fused graph metadata also emits the unselected per-request lengths.
  at::Tensor full_cache_seqlens, full_cu_seqlens_k, static_extend_seq_lens;
  DsaIndexerMetadata indexer;
  // MHA_ONE_SHOT uses packed request rows and expanded per-head K/V.
  // The model stores latent KV first, then gathers these indices for kv_b
  // when any row has a cached prefix; unprefixed batches retain live KV.
  bool use_mha = false;
  bool use_fp8_k_scale = false;
  std::shared_ptr<FlashInferSparseMla::Plan> sparse_mla_plan;
  at::Tensor dense_cu_seqlens_q, dense_cu_seqlens_k, mha_one_shot_kv_indices;
  std::int64_t max_seq_len_q = 0, max_seq_len_k = 0;
};
struct DsaAttentionForwardArgs final : AttentionForwardArgs {
  // The fused pooled-topk transform emits physical token ids, including the
  // always-selected unfinished tail; unused columns contain -1.
  at::Tensor topk_indices;
  // RoPE MLA (qk_rope_head_dim > 0), forward_absorb_core's extra arguments.
  // With q_rope/k_rope defined, q is the absorbed q_nope [tokens, heads,
  // kv_lora_rank] and k the latent k_nope [tokens, (1,) kv_lora_rank]; without
  // them q is the merged [tokens, heads, kv_lora_rank + qk_rope_head_dim] row
  // and k carries no RoPE (NoPE pools only). A defined cos_sin_cache (FP32
  // [max_position, qk_rope_head_dim]) selects _fuse_rope_for_trtllm_mla: on a
  // raw FP8 pool the backend applies RoPE and quantizes in one FlashInfer
  // rope_quantize launch at forward_batch.positions; otherwise RoPE has
  // already been applied by the model.
  at::Tensor q_rope, k_rope, cos_sin_cache;
  bool is_neox = false;
  // Narrows topk_indices and the RoPE rows to the real rows together with the
  // queries.
  [[nodiscard]] std::unique_ptr<AttentionForwardArgs> with_real_rows(std::int64_t rows) const override {
    const auto narrow = [rows](const at::Tensor& t) {
      return t.defined() ? t.narrow(0, 0, rows) : t;
    };
    auto result = std::make_unique<DsaAttentionForwardArgs>();
    result->topk_indices = narrow(topk_indices);
    result->q_rope = narrow(q_rope);
    result->k_rope = narrow(k_rope);
    result->cos_sin_cache = cos_sin_cache;
    result->is_neox = is_neox;
    return result;
  }
  bool has_k_rope() const override { return k_rope.defined(); }
};
struct DsaAttentionOptions {
  std::int64_t index_topk = 0, local_heads = 0;
  bool use_gdc = false;  // architecture supports PDL; supplied by adapter
  bool supports_mha_one_shot = true;
  // Defaults; adapter-supplied resolved limits can override.
  std::int64_t dense_prefill_kv_len_threshold = 2048;
  std::int64_t max_kv_chunk_capacity = 128 * 1024;
  // Resolved by the model adapter.
  std::string sparse_backend = "fa3";
  std::string dense_backend = "fa3";
  std::int64_t workspace_bytes = 384 * 1024 * 1024;
  std::int64_t max_queries = 0;
  // dsa_backend's process-wide get_buffer("dsa_trtllm_workspace"): the
  // target and draft backends share one TRT-LLM workspace of at least
  // workspace_bytes. Undefined allocates one for this backend.
  at::Tensor trtllm_workspace;
};

// Sparse/absorbed MLA attention for CUDA DSA. The pool descriptor selects the
// index layout: pooled NoPE keys (index_kpool > 1, IndexerKPool) or unpooled
// per-token keys (index_kpool == 1, the V3.2 Indexer) with or without a RoPE
// tail. Resolved backends select FA3 (BF16 NoPE), FlashInfer FA3 MLA (E4M3 KV
// with BF16 queries, NoPE) or TRT-LLM (BF16/raw FP8, NoPE or RoPE), without
// device-name branches. Short eager prefill uses expanded BF16 FA3 or TRT-LLM
// ragged MHA. Speculation uses the fixed-width target-verify /
// draft-extend-v2 contracts (pooled tails only for pooled keys).
class DsaAttentionBackend final : public AttentionBackend {
 public:
  DsaAttentionBackend(DSATokenToKVPool&, RequestToTokenPool&,
      const PackageKernels&, std::shared_ptr<FlashAttentionOps>, DsaAttentionOptions,
      std::shared_ptr<TopkV2Ops> indexer_ops = {});
  static std::shared_ptr<DsaAttentionMetadata> build_metadata(
      const DSATokenToKVPool&, const RequestToTokenPool&, const ForwardBatch&,
      std::int64_t index_topk, bool full_context_table = false);
  void init_forward_metadata_out_graph(ForwardBatch&, bool = false) override;
  void init_cuda_graph_state(std::int64_t, std::int64_t) override;
  std::int64_t get_cuda_graph_seq_len_fill_value() const override { return 1; }
  IndexerMetadata* get_indexer_metadata(std::int64_t, ForwardBatch&) override;
  at::Tensor forward_decode(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
  at::Tensor forward_extend(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*) override;
 private:
  static void update_fused_graph_metadata(const PackageKernels&, const DSATokenToKVPool&,
      const RequestToTokenPool&, DsaAttentionMetadata&, const ForwardBatch&, std::int64_t);
  static std::shared_ptr<DsaAttentionMetadata> build_metadata_impl(
      const DSATokenToKVPool&, const RequestToTokenPool&, const ForwardBatch&,
      std::int64_t, bool, std::shared_ptr<DsaAttentionMetadata>, const PackageKernels* = nullptr);
  at::Tensor run(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const RadixAttention&, ForwardBatch&, bool, const AttentionForwardArgs*);
  DSATokenToKVPool& pool_;
  RequestToTokenPool& requests_;
  const PackageKernels& kernels_;
  std::shared_ptr<FlashAttentionOps> ops_;
  DsaAttentionOptions options_;
  // Absent for consumers supplying their own precomputed physical indices.
  std::shared_ptr<TopkV2Ops> indexer_ops_;
  std::unique_ptr<FlashInferSparseMla> flashinfer_mla_;
  std::shared_ptr<FlashInferSparseMla::Plan> eager_mla_plan_;
  std::int64_t eager_mla_rows_ = 0;
  std::unique_ptr<TrtllmSparseMla> trtllm_;
  std::unique_ptr<TrtllmRaggedAttention> ragged_;
  // High-water ragged scratch storage, scoped to this backend's device rather
  // than process-global. Metadata borrows views.
  at::Tensor ragged_key_, ragged_scale_;
  std::int64_t graph_max_bs_ = 0;
  bool fused_kpool_metadata_ = false;
  std::map<std::tuple<ForwardMode, std::int64_t, std::int64_t>,
      std::shared_ptr<DsaAttentionMetadata>> graphs_;
  // init_cuda_graph_state's decode_cuda_graph_metadata: one full-context page
  // table set sized by the largest captured bucket; every bucket and forward
  // mode slices it, so its memory is the maximum, not the sum, over buckets.
  at::Tensor graph_page_table_1_, graph_real_page_table_, graph_pooled_real_page_table_;
};
struct DsaAttentionBackendParameters {
  DSATokenToKVPool& pool;
  RequestToTokenPool& requests;
  const PackageKernels& kernels;
  std::shared_ptr<FlashAttentionOps> ops;
  DsaAttentionOptions options;
  std::shared_ptr<TopkV2Ops> indexer_ops;
};
void register_dsa_attention_backend(AttentionBackendRegistry&);
}  // namespace qvac_grid
