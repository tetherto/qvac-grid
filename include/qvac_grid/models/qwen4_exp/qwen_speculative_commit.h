#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {

class MambaStatePool;

// Commits the verified recurrent states of one rank's pool: scatter the
// TARGET_VERIFY state after step steps[i] of verify row i into slot slots[i],
// for the GDN SSM state, the GDN convolution window and the PLE
// short-convolution window, and the state after track_steps[i] into
// track_slots[i] (the prefix-cache checkpoint; both undefined without
// tracking). A negative step or slot leaves the row's slot unchanged. With
// the lossless tuple verify the SSM states are replayed from slots[i]'s
// pre-verify state, the checkpoints first. slots and steps are int32 [rows],
// track_slots and track_steps int32 [n <= rows] for the first n rows, all on
// the pool's device; the launches are graph-safe and never synchronize the
// host.
void commit_speculative_states(const MambaStatePool &pool,
                               const at::Tensor &slots,
                               const at::Tensor &steps,
                               const at::Tensor &track_slots = {},
                               const at::Tensor &track_steps = {});

} // namespace qvac_grid
