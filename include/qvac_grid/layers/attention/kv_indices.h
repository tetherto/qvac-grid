#pragma once

#include "qvac_grid/kernels/package_kernels.h"

namespace qvac_grid {

// Graph CSR indices describe logical request histories, including repeated
// cached prefixes. Their capacity is independent of the physical KV pool.
std::int64_t cuda_graph_kv_indices_capacity(std::int64_t max_num_tokens,
                                          std::int64_t max_context_len);

// Programs per request for a create_flashinfer_kv_indices_triton launch
// (spec_kv_index_token_blocks): 1 below a 32768-wide request table,
// otherwise one program per 8192 tokens of the longest-row bound, at most
// 512 programs in total. `kv_lens_sum` is a host upper bound on the longest
// row (the batch's length sum); a negative value falls back to the table
// width. Any count gathers the same indices; it only changes parallelism.
std::int64_t kv_index_token_blocks(std::int64_t table_width,
                                   std::int64_t kv_lens_sum,
                                   std::int64_t batch_size);

// All inputs and outputs are device tensors; callers retain CPU lengths only
// where a backend's planner needs them. `kv_lens_sum` sizes the per-request
// token blocks (kv_index_token_blocks): a long row is gathered by several
// programs instead of one program walking the whole history.
void create_flashinfer_kv_indices(const PackageKernels& kernels,
    const at::Tensor& req_to_token, const at::Tensor& req_pool_indices,
    const at::Tensor& seq_lens, const at::Tensor& kv_indptr,
    const at::Tensor& kv_indices, const at::Tensor& kv_start_idx = {},
    std::int64_t kv_lens_sum = -1);
void create_kv_indptr(const at::Tensor& seq_lens, const at::Tensor& kv_indptr);

// FA3's page-strided req_to_token gather (page size one is a token table).
at::Tensor create_flashattention_page_table(const at::Tensor& req_to_token,
    const at::Tensor& req_pool_indices, std::int64_t max_seq_len,
    std::int64_t page_size);

// Update persistent FA3 graph buffers in one launch. Only live pages are
// written; attention bounds reads by lengths.
void update_flashattention_decode_metadata(const PackageKernels& kernels,
    const at::Tensor& req_to_token, const at::Tensor& req_pool_indices,
    const at::Tensor& seq_lens, const at::Tensor& cache_seqlens_int32,
    const at::Tensor& cu_seqlens_k, const at::Tensor& page_table,
    std::int64_t page_size);

}  // namespace qvac_grid
