#pragma once

#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/layers/attention/kda_attn_backend.h"
#include "qvac_grid/layers/attention/dsa_attention_backend.h"

namespace qvac_grid {
// Model mapping from scheduler request rows to the shared recurrent backend.
// Prepared outside graphs; DSA metadata stays with the DSA attention backend.
struct Glm5NextForwardMetadata {
  GatedDeltaBatch linear;
  KDATrackMetadata track;
};
// Worker-owned EAGLE verify inputs. Scratch rows are positional, independently
// of request/recurrent slots; trailing graph padding never owns working state.
struct Glm5NextVerifyInput final : DsaSpecInput {
  std::int64_t real_batch_size = -1;
  at::Tensor retrieve_next_token, retrieve_next_sibling;
};
Glm5NextForwardMetadata make_glm5_next_forward_metadata(
    const ForwardBatch&, const std::vector<std::int64_t>& recurrent_slots,
    std::int64_t recurrent_capacity, std::int64_t convolution_state_length,
    std::int64_t request_capacity = 0, bool flashinfer_checkpoints = false);
}  // namespace qvac_grid
