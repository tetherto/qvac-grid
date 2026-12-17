#pragma once

#include <ATen/ATen.h>
#include <cstdint>

#include "qvac_grid/mem_cache/mamba_state_pool.h"

namespace qvac_grid {
class PackageKernels;

// The GDN ReplaySSM spec-verify (--enable-linear-replayssm-spec, linear draft
// chain).
//
// gdn_replayssm_spec_decode(launch_mode="verify"): the verify output of each
// request's draft window, reconstructed from the frozen checkpoint
// (ssm_states [slots, HV, V, K]) and the request's committed ring history,
// without writing per-draft states; this window's compact (d, k, g) records
// (and their low parts) are appended at the ring's write position. q/k
// [T, H, K] and v [T, HV, V] may be strided over tokens; a/b [T, HV].
// ssm_state_indices int32 [B] (padding -1), replay_indices int32 [B] (the
// request rows), query_start_loc int32 [B + 1]. Returns [T, HV, V].
[[nodiscard]] at::Tensor gdn_replayssm_spec_verify(
    const PackageKernels& kernels, const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const at::Tensor& a, const at::Tensor& b,
    const at::Tensor& a_log, const at::Tensor& dt_bias, const at::Tensor& ssm_states,
    const GDNReplaySSMRing& ring, const at::Tensor& query_start_loc,
    const at::Tensor& ssm_state_indices, const at::Tensor& replay_indices,
    std::int64_t max_spec_len);

// commit_gdn_replayssm_after_verify: advance the request cursors by each
// row's accepted count (accept_lens, incl. the bonus token), materialize the
// rows whose ring is due (every row with fold_every_commit; otherwise when a
// next window could overflow, max_spec_len the draft width) into the
// pool's checkpoint, snapshot interval-crossing states into track slots
// (track_indices/track_steps, both undefined without tracking), then roll
// back the convolution windows to last_correct_step_indices and commit the
// PLE side states (commit_ple_states_after_verify). state_indices: the verify
// rows' working slots; replay_indices: their ring rows.
void commit_gdn_replayssm_after_verify(
    const PackageKernels& kernels, MambaStatePool& pool,
    const at::Tensor& state_indices, const at::Tensor& replay_indices,
    const at::Tensor& accept_lens, const at::Tensor& last_correct_step_indices,
    bool fold_every_commit, std::int64_t max_spec_len,
    const at::Tensor& track_indices = {}, const at::Tensor& track_steps = {});

}  // namespace qvac_grid
