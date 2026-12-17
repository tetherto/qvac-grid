#pragma once
#include <memory>
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_attention.h"
#include "qvac_grid/models/deepseek_v4/deepseek_v4_low_ratio_source_layer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_paged_indexer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_deep_gemm_indexer.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_sparse_attention.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_index_selection.h"
#include "qvac_grid/models/deepseek_v41/deepseek_v41_late_layer.h"
namespace qvac_grid {
struct DeepseekV41DeepGemmIndexState;
// Complete groups retain the scheduler's padding location 0. Only incomplete
// groups use the -1 sentinel.
at::Tensor low_ratio_compression_locations(std::int64_t ratio,
    const at::Tensor& causal_lengths,const at::Tensor& raw_locations);
// Newest-first causal rows, with aligned padding left at -1. Kept separate
// from model weights for metadata checks.
std::pair<at::Tensor,at::Tensor> deepseek_v41_causal_swa_metadata(
    DeepseekAotOps& ops,const at::Tensor& request_table,
    const at::Tensor& full_to_swa,const at::Tensor& requests,
    const at::Tensor& positions,std::int64_t window);
// Model-owned per-forward state. Physical allocation and request ownership stay
// in the worker; each forward snapshots the tables before any layer reads them.
struct DSV4LowRatioMetadata final : AttentionMetadata, IndexerMetadata {
  at::Tensor positions, requests, raw_locations, swa_locations;
  at::Tensor request_table, page_table, swa_indices, swa_lengths;
  at::Tensor request_slots, full_to_swa, tail_rows;
  at::Tensor compress_extend_start, compress_extend_lengths;
  std::int64_t compress_draft_len{};
  std::vector<bool> whole_extend;
  std::vector<std::int64_t> sequence_lengths, extend_lengths;
  std::array<at::Tensor,3> compressed_locations, lengths, attention_lengths, selected, raw_selected;
  // selected[r] holds every visible key of every row (prefill select-all):
  // later full indexers at ratio r may reuse it.
  std::array<bool,3> selected_all{};
  at::Tensor candidates, candidate_mask;
  // SM100 DeepGEMM indexer plans per ratio and the candidate source's sparse
  // table (deepseek_v41_deep_gemm_indexer.h).
  std::shared_ptr<DeepseekV41DeepGemmIndexState> deep_gemm_index;
  std::array<DeepseekV41DecodeSchedule,3> schedules;
  std::unique_ptr<DeepseekV41SparsePrefill> sparse_prefill;
  AttentionHeadPadding query_padding;
  bool speculative{};
  bool decode{}, late_tail{}, graph_owned{};
  std::int64_t max_sequence_length{};
};
// Recorded by AttentionBackend::init_forward_metadata_in_graph. Every output
// is derived from stable live input buffers, including changed request rows.
void prepare_low_ratio_decode_metadata(DeepseekAotOps&, DSV4LowRatioMetadata&,
    std::int64_t window, std::int64_t topk);
// Key columns the indexer scores at compression ratio `ratio`. Decode and
// target verify score the request table's capacity, the width their captured
// graphs use; score and top-k kernels stop
// at each row's length. Uncaptured decode (an attention-DP shard beside a
// prefilling shard) then shares the graphs' Triton specializations instead of
// compiling one per sequence length. Prefill takes the batch's longest
// sequence.
std::int64_t low_ratio_index_key_width(const DSV4LowRatioMetadata&, std::int64_t ratio);
}  // namespace qvac_grid
