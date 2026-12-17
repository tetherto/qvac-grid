#pragma once

#include <ATen/ATen.h>
#include <cstdint>

namespace qvac_grid {
struct ForwardBatch;
class PackageKernels;
class MambaStatePool;
class PagedAttentionKvPool;

// spec_utils.prepare_mamba_track_for_verify. The scheduler has resolved the
// forward's track destinations before launch; refresh them and remove stale
// extend-time tracking. TARGET_VERIFY commits tracking only after acceptance.
void prepare_mamba_track_for_verify(ForwardBatch&, const at::Tensor& track_indices,
                                    bool enable_mamba_extra_buffer);

// spec_utils.commit_mamba_states_after_verify. State/track indices are the
// forward's captured destinations, never a post-forward request-table gather.
// A null pool is the FULL-only no-op. accept_lens includes the bonus token.
// ring_indices: the verify rows' ReplaySSM ring rows (ForwardStateSlots.ring),
// required when the pool holds the --enable-linear-replayssm-spec ring.
void commit_mamba_states_after_verify(const PackageKernels&, MambaStatePool*,
    const at::Tensor& state_indices, const at::Tensor& accept_lens,
    const at::Tensor& accept_index, std::int64_t draft_token_num,
    const at::Tensor& seq_lens, const at::Tensor& track_indices,
    std::int64_t track_interval, const at::Tensor& ring_indices = {});

// spec_utils.move_accept_tokens_to_target_kvcache. Only the immutable verify
// window supplies source and destination locations; request rows may already
// have been recycled by the time this runs. The target pool owns the copy plan.
void move_accept_tokens_to_target_kvcache(PagedAttentionKvPool&,
    const at::Tensor& accept_index, const at::Tensor& verify_loc,
    std::int64_t draft_token_num);
}  // namespace qvac_grid
