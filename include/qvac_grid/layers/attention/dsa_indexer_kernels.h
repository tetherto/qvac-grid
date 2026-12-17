#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <utility>

namespace qvac_grid {
class PackageKernels;
class TopkV2Ops;
struct DsaTopkMapping {
  at::Tensor page_table, offsets, row_starts, seq_lens, page_table_row_index;
  std::int64_t out_rows = -1;
  at::Tensor topk_v2_plan;
};
// All specializations resolve through the package or compile sidecar. Warm
// before CUDA graph capture.
std::pair<at::Tensor, at::Tensor> dsa_indexer_act_quant(
    const PackageKernels&, const at::Tensor&, std::int64_t block_size, bool round_scale);
at::Tensor dsa_indexer_rotate(const PackageKernels&, const at::Tensor&);
at::Tensor dsa_kpool_topk(const PackageKernels&, TopkV2Ops&, const at::Tensor& logits,
    const at::Tensor& group_lengths, std::int64_t pool_size, std::int64_t topk,
    const DsaTopkMapping& = {});

// ---- V3.2 Indexer (unpooled per-token keys), CUDA fused path ----
// indexer_k.fused_k_indexer_norm_rope_store: LayerNorm (FP32 weight/bias),
// RoPE on the leading 64 dims (interleaved), FP8 act-quant and the paged
// index-K write, in one launch (TVM-FFI module
// dpsk_v32_k_indexer_norm_rope_store_p<page>_bf16_t_<pdl>_<page>).
// `cache` is the layer's uint8 [pages, page_size * 132] index buffer.
void dsa_indexer_fused_k_store(const PackageKernels&, const at::Tensor& key,
    const at::Tensor& cache, const at::Tensor& locations, const at::Tensor& norm_weight,
    const at::Tensor& norm_bias, double eps, const at::Tensor& cos_sin_cache,
    const at::Tensor& positions, std::int64_t page_size, bool use_pdl);
// indexer_q.fused_q_indexer_rope_first_quant: RoPE on the leading 64 dims,
// FP8 act-quant (no Hadamard) and the head gate
// weights * weight_scale * q_scale, as FP32 [tokens, heads, 1]
// (dpsk_v4_main_q_indexer_rope_first_quant_bf16_t_<pdl>_true_false).
std::pair<at::Tensor, at::Tensor> dsa_indexer_fused_q(const PackageKernels&,
    const at::Tensor& query, const at::Tensor& head_weights, double weight_scale,
    const at::Tensor& cos_sin_cache, const at::Tensor& positions, bool use_pdl);
// dsa_index_k_cache.GetKAndS (Triton): gather each request's first
// seq_lens[i] index keys through its page table, concatenated by request.
// Returns FP8 keys [rows, head_dim] and FP32 scales [rows].
std::pair<at::Tensor, at::Tensor> dsa_indexer_gather_keys(const PackageKernels&,
    const at::Tensor& cache, const at::Tensor& page_table, const at::Tensor& seq_lens,
    std::int64_t rows, std::int64_t max_seq_len, std::int64_t page_size, std::int64_t head_dim);
}  // namespace qvac_grid
