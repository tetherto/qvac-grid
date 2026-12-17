#pragma once
#include <ATen/ATen.h>
#include <cstdint>
#include <functional>
#include <vector>
#include "qvac_grid/model_executor/forward_batch.h"

namespace qvac_grid {
class PackageKernels;
// prepare_for_draft: assign the chain's cache window once, retaining the
// committed prefix independently of each step's advancing positions.
std::vector<ForwardBatch> eagle_draft_decode_batches(const PackageKernels&,
    const at::Tensor& request_table, const at::Tensor& bases,
    const at::Tensor& slots, std::int64_t steps);
// prepare_for_draft_extend: retain the verify window's positions, request
// rows and physical locations; prepare all fixed-width lengths in one launch.
ForwardBatch eagle_draft_extend_batch(const PackageKernels&, const ForwardBatch& verify);
// Draft extend: align target image/text embeddings with rotated IDs, replacing
// each request's tail with the draft's embedding of its tail token.
at::Tensor eagle_rotate_embeddings(const at::Tensor& embeddings,
    const std::vector<std::int64_t>& lengths, const at::Tensor& tails);
// assign_extend_cache_locs / fill_accept_out_cache_loc: packed move locations
// for the accepted tree nodes, with slot zero filling the unused suffix.
struct EagleKvMoveLocations { at::Tensor target, source; };
EagleKvMoveLocations eagle_kv_move_locations(const at::Tensor& accept_index,
    const at::Tensor& verify_loc, std::int64_t draft_tokens);
// Sync-free EAGLE attention rows (spec v2 with needs_cpu_seq_lens false):
// committed lengths stay on device. Rows [0, live) write
// req_to_token[request, base + first + t] at position base + first + t
// (+ the row's position offset) and attend over base + first + tokens
// entries; padded rows write slot 0 at pad_position over pad_kv entries.
// requests/bases/position_offsets are device int64 [rows].
struct EagleDeviceAttention { at::Tensor positions, cache_loc, kv_lens; };
EagleDeviceAttention eagle_device_attention(const at::Tensor& req_to_token,
    const at::Tensor& requests, const at::Tensor& bases, const at::Tensor& position_offsets,
    std::int64_t live, std::int64_t first, std::int64_t tokens, std::int64_t pad_kv,
    std::int64_t pad_position);
struct EagleTreeInfo { at::Tensor scores, tokens, parents; };
struct EagleTopKSelection {
  at::Tensor input_ids, hidden_states, scores;
  EagleTreeInfo tree_info;
};
EagleTopKSelection select_top_k_tokens(std::int64_t step, const at::Tensor& topk_p,
    const at::Tensor& topk_index, const at::Tensor& hidden_states,
    const at::Tensor& scores, std::int64_t topk);
struct EagleDraftResults { at::Tensor parent_list, top_scores_index, draft_tokens; };
EagleDraftResults organize_draft_results(const std::vector<at::Tensor>& scores,
    const std::vector<at::Tensor>& tokens, const std::vector<at::Tensor>& parents,
    std::int64_t num_draft_tokens);
enum class TreeMaskMode : std::int64_t { FULL_MASK = 0, QLEN_ONLY = 1, QLEN_ONLY_BITPACKING = 2 };
struct EagleTree {
  at::Tensor tree_mask, positions, retrieve_index, retrieve_next_token,
      retrieve_next_sibling, draft_tokens;
};
// The caller supplies the compiled kernel; CPU differentials can substitute a
// recording kernel to inspect the wrapper's full launch contract.
using EagleTreeKernel = std::function<void(const at::Tensor&, const at::Tensor&,
    const at::Tensor&, EagleTree&, std::int64_t, std::int64_t, std::int64_t, TreeMaskMode)>;
EagleTree build_tree_kernel_efficient(const EagleTreeKernel& kernel,
    const at::Tensor& bonus_tokens, const at::Tensor& parent_list,
    const at::Tensor& top_scores_index, const at::Tensor& draft_tokens,
    const at::Tensor& seq_lens, std::int64_t seq_lens_sum, std::int64_t topk,
    std::int64_t spec_steps, std::int64_t num_verify_tokens,
    TreeMaskMode mode = TreeMaskMode::FULL_MASK, at::Tensor tree_mask_buf = {},
    bool fill_prefix_mask = true);
EagleTree build_tree_kernel_efficient(const PackageKernels& kernels,
    const at::Tensor& bonus_tokens, const at::Tensor& parent_list,
    const at::Tensor& top_scores_index, const at::Tensor& draft_tokens,
    const at::Tensor& seq_lens, std::int64_t seq_lens_sum, std::int64_t topk,
    std::int64_t spec_steps, std::int64_t num_verify_tokens,
    TreeMaskMode mode = TreeMaskMode::FULL_MASK, at::Tensor tree_mask_buf = {},
    bool fill_prefix_mask = true);
} // namespace qvac_grid
