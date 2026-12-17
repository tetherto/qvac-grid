#include "qvac_grid/speculative/spec_utils.h"

#include "qvac_grid/speculative/eagle_utils.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/layers/attention/gdn_replayssm_spec.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"

namespace qvac_grid {
void prepare_mamba_track_for_verify(ForwardBatch& batch,
    const at::Tensor& track_indices, bool enable_mamba_extra_buffer) {
  if (!enable_mamba_extra_buffer) return;
  batch.mamba_track_indices = track_indices;
  batch.mamba_track_mask = at::Tensor();
  batch.mamba_track_seqlens = at::Tensor();
  batch.mamba_track_mask_cpu.reset();
  batch.mamba_track_seqlens_cpu.reset();
}

void commit_mamba_states_after_verify(const PackageKernels& kernels,
    MambaStatePool* pool, const at::Tensor& state_indices,
    const at::Tensor& accept_lens, const at::Tensor& accept_index,
    std::int64_t draft_token_num, const at::Tensor& seq_lens,
    const at::Tensor& track_indices, std::int64_t track_interval,
    const at::Tensor& ring_indices) {
  if (!pool || accept_index.numel() == 0) return;
  const auto lens = accept_lens.to(at::kInt);
  const auto steps = verify_commit_steps(kernels, accept_index,
      lens, track_indices.defined() ? seq_lens : at::Tensor(),
      draft_token_num, track_interval);
  // Circular ReplaySSM (GDN, topk <= 1): the ring owns the SSM state.
  // Advance the request cursors by the accepted count (incl. the bonus
  // token), fold capacity rows into `temporal`, and roll back conv. A
  // 16-bit checkpoint folds every commit; an FP32 one when a window is due.
  if (pool->replayssm_spec_reserved()) {
    TORCH_CHECK(ring_indices.defined() && ring_indices.size(0) >= state_indices.size(0),
        "the GDN ring is indexed per request");
    commit_gdn_replayssm_after_verify(kernels, *pool, state_indices,
        ring_indices.slice(0, 0, state_indices.size(0)), lens, steps.last_correct,
        /*fold_every_commit=*/pool->packed_gdn_temporal().scalar_type() != at::kFloat,
        draft_token_num, track_indices, steps.track);
    return;
  }
  commit_verify_states(kernels, *pool, state_indices, steps, track_indices);
}

void move_accept_tokens_to_target_kvcache(PagedAttentionKvPool& pool,
    const at::Tensor& accept_index, const at::Tensor& verify_loc,
    std::int64_t draft_token_num) {
  const auto locations = eagle_kv_move_locations(accept_index, verify_loc, draft_token_num);
  pool.move_kv_cache(locations.target, locations.source);
}
}  // namespace qvac_grid
