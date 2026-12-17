#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {
class PackageKernels;

// Borrowed tensors for the speculative rejection-sampling kernels.
// predict/index/count are caller-owned scratch, overwritten by each launch.
struct ChainSamplingInput {
  at::Tensor predicts, accept_index, accept_token_num;
  at::Tensor candidates, retrieve_index, uniforms, final_uniforms;
  at::Tensor target_probs, draft_probs;
};
void launch_speculative_sampling_classic(const PackageKernels&,
    const ChainSamplingInput&, bool block_verification = false);
// Returns the selected split path for differential coverage. No policy knob:
// dispatch and per-stream scratch lifetime are fixed, including cold capture.
bool chain_speculative_sampling(const PackageKernels&,
    const ChainSamplingInput&, bool block_verification = false);
}  // namespace qvac_grid
