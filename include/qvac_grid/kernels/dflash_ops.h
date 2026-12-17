#pragma once

#include "qvac_grid/kernels/triton_specialization.h"

#include <ATen/ATen.h>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {
class PackageKernels;

void prepare_dflash_draft_block_unchecked(const PackageKernels&,
    const at::Tensor& bonus_tokens, const at::Tensor& prefix_lens,
    const at::Tensor& req_pool_indices, const at::Tensor& req_to_token,
    const at::Tensor& block_ids, const at::Tensor& positions,
    const at::Tensor& cache_locs, std::int64_t mask_token_id);
// The launch arguments of the two contiguous block kernels above/below.
TritonLaunchArgs prepare_dflash_draft_block_args(const at::Tensor& bonus_tokens,
    const at::Tensor& prefix_lens, const at::Tensor& req_pool_indices,
    const at::Tensor& req_to_token, const at::Tensor& block_ids,
    const at::Tensor& positions, const at::Tensor& cache_locs, std::int64_t mask_token_id);
TritonLaunchArgs dflash_accept_bonus_args(const at::Tensor& candidates,
    const at::Tensor& target_top1, const at::Tensor& accept_lens,
    const at::Tensor& commit_lens, const at::Tensor& bonus_ids, const at::Tensor& out_tokens,
    const at::Tensor& prefix_lens, const at::Tensor& new_seq_lens);
// (kernel, key) of every draft-block preparation and accept/bonus launch a
// DFLASH worker makes for up to max_requests requests: int64 [bs] tokens and
// lengths, int32 [bs] accept/commit counts and [bs, block_size] rows.
std::vector<std::pair<std::string, std::string>> dflash_step_warmup_keys(
    const at::Tensor& req_to_token, std::int64_t max_requests, std::int64_t block_size,
    std::int64_t mask_token_id);
// Packed request-table gather used by the worker fallback.
at::Tensor assign_extend_cache_locs(const PackageKernels&, const at::Tensor& reqs,
    const at::Tensor& table, const at::Tensor& start, const at::Tensor& end,
    std::int64_t batch_size, std::int64_t draft_tokens);

void compute_dflash_accept_bonus_triton_unchecked(const PackageKernels&,
    const at::Tensor& candidates, const at::Tensor& target_top1,
    const at::Tensor& accept_lens, const at::Tensor& commit_lens,
    const at::Tensor& bonus_ids, const at::Tensor& out_tokens,
    const at::Tensor& prefix_lens, const at::Tensor& new_seq_lens);
std::pair<at::Tensor, at::Tensor> compute_dflash_correct_drafts_and_bonus(
    const PackageKernels&, const at::Tensor& candidates, const at::Tensor& target_predict);

// Borrows both request tables and optionally maps full IDs to the target's SWA
// IDs. The draft table is updated in place.
void rebuild_compact_draft_req_to_token(const PackageKernels&,
    const at::Tensor& draft_req_to_token, const at::Tensor& target_req_to_token,
    const at::Tensor& req_pool_indices, const at::Tensor& suffix_start,
    const at::Tensor& draft_prefix_lens, const at::Tensor& verify_out_cache_loc_2d,
    std::int64_t batch_size, std::int64_t block_size,
    const at::Tensor& full_to_swa = {});

// Specializations are compiled by the existing package sidecar before graph
// capture, never in the serving process.
at::Tensor dflash_grouped_conv(const PackageKernels& kernels,
    const at::Tensor& hidden_states, const at::Tensor& delta,
    const at::Tensor& base, std::int64_t block_size,
    std::int64_t group_size, std::int64_t taps);

std::pair<at::Tensor, at::Tensor> selector_walk_triton(
    const PackageKernels& kernels, const at::Tensor& candidate_ids,
    const at::Tensor& scores, const at::Tensor& uniforms,
    const at::Tensor& temperatures, const at::Tensor& greedy_mask);
}  // namespace qvac_grid
