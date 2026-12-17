#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>
#include <ATen/ATen.h>
#include "qvac_grid/kernels/triton_specialization.h"

namespace qvac_grid {

// Host portion of the k-pool extend plan. These are the rows uploaded before
// graph capture; persistent unfinished pools live in DSATokenToKVPool.
struct KPoolCpuPlan {
  std::vector<std::int64_t> pool_batch_idx, pool_req, pool_pool_id;
  std::vector<std::int64_t> pool_n_from_tail, pool_chunk_src, pool_tail_logical_base;
  std::vector<std::int64_t> tail_req, tail_dst_logical_start, tail_chunk_src, tail_n_write;
  std::vector<std::int64_t> ragged_q_len, ragged_pool_pages, cu_pages_excl, cu_q_len_excl;
  std::int64_t total_pool_pages = 0;
};

KPoolCpuPlan make_kpool_cpu_plan(std::span<const std::int64_t> seq_lens,
    std::span<const std::int32_t> extend_lens, std::span<const std::int64_t> req_rows,
    std::int64_t kpool, std::int64_t index_page_size);

class PackageKernels;
class DSATokenToKVPool;
// Finite Triton alignment/integer classes of the packed int32 plan.
// Bounds come from the request pool, context limit and index-cache descriptor.
std::vector<std::string> kpool_ragged_layout_warmup_signatures(
    std::int64_t max_requests, std::int64_t max_context_length,
    std::int64_t index_page_size, std::int64_t kpool);
void warmup_kpool_extend_plan(const PackageKernels&, std::int64_t max_requests,
    std::int64_t max_context_length, std::int64_t index_page_size, std::int64_t kpool);
// The tail scatter of DSATokenToKVPool::compress_index_extend: its launch
// arguments, and the finite alignment classes of the plan's packed uploads
// for up to max_requests rows (one tail per request), compiled at startup.
TritonLaunchArgs kpool_tail_updates_args(const at::Tensor& key, const at::Tensor& score,
    const at::Tensor& tail_k, const at::Tensor& tail_score, const at::Tensor& tail_req,
    const at::Tensor& dst_start, const at::Tensor& chunk_src, const at::Tensor& n_write,
    std::int64_t kpool, std::int64_t head_dim);
std::vector<std::string> kpool_tail_updates_warmup_keys(const at::Tensor& tail_k,
    const at::Tensor& tail_score, std::int64_t max_requests, std::int64_t kpool,
    std::int64_t head_dim);
void warmup_kpool_tail_updates(const PackageKernels&, const DSATokenToKVPool&,
    std::int64_t max_requests);
// Device portion of the k-pool extend plan. Packed host uploads keep their
// dtype and layout; allocator page ids stay in the request table.
struct KPoolExtendPlan {
  at::Tensor req, pool_id, n_from_tail, chunk_src, tail_logical_base, write_loc;
  at::Tensor tail_req, tail_dst_logical_start, tail_chunk_src, tail_n_write;
  at::Tensor pooled_seq_lens_expanded, ragged_concat_page_table, ragged_q_ks, ragged_q_ke;
  std::int64_t ragged_total_k_rows = 0;
};
KPoolExtendPlan make_kpool_extend_plan(const PackageKernels&, const KPoolCpuPlan&,
    const at::Tensor& real_page_table, const at::Tensor& expanded_seq_lens,
    std::int64_t kpool, std::int64_t index_page_size);

// Fixed-width speculative ring writes. All candidate tokens enter the enlarged
// tail; only accepted draft-extend pools are compressed, so a rejected suffix
// cannot pollute the accepted prefix.
struct KPoolWritePlan {
  at::Tensor req, write_start, tail_logical_start, write_loc;
  at::Tensor pool_seqlens_per_q, seqlens_per_q, effective_n_per_batch;
  std::int64_t num_draft_tokens = 0;
};
KPoolWritePlan make_kpool_write_plan(std::int64_t batch_size,
    std::int64_t num_draft_tokens, std::int64_t kpool, at::Device,
    bool draft_extend);
void update_kpool_write_plan(const PackageKernels&, KPoolWritePlan&,
    const at::Tensor& write_start, const at::Tensor& req_pool_indices,
    const at::Tensor& real_page_table, std::int64_t kpool,
    const at::Tensor& effective_n_per_batch = {});

}  // namespace qvac_grid
