#pragma once

#include "qvac_grid/layers/attention/gated_delta_net.h"
#include "qvac_grid/layers/packed_ngram_plan.h"
#include "qvac_grid/layers/attention/qsa_extend_plan.h"
#include "qvac_grid/models/qwen4_exp/qwen_extend_track.h"
#include <ATen/ATen.h>
#include <cstdint>
#include <optional>
#include <vector>

namespace qvac_grid {

struct QwenPackedPrefillMetadata {
  at::Tensor host_input_ids;
  std::vector<std::int32_t> start_locs;
  std::vector<std::int32_t> sequence_lens;
  std::vector<std::int64_t> state_slots;
  std::vector<std::int64_t> recurrent_state_slots;
  std::int64_t num_prefill_sequences = -1;
  // Prefix-cache checkpoints of this extend (rows as above) and each rank's
  // GDN track indices built from them; null when nothing is tracked.
  const QwenExtendTrack *track = nullptr;
  const std::vector<GatedDeltaExtendTrack> *gdn_tracks = nullptr;
};

// Model-owned live metadata, refilled before every breakable graph replay.
// Eager callbacks retain this holder, never a stack ForwardBatch or its views.
struct QwenPrefillBatch {
  std::int64_t num_tokens = 0;
  std::vector<at::Tensor> positions, token_ids, states, recurrent_states;
  QwenPackedPrefillMetadata metadata;
  std::optional<QwenExtendTrack> track;
  std::vector<GatedDeltaExtendTrack> gdn_tracks;
  // Rebuilt with this live forward; every GDN eager bridge reads one plan
  // per local rank, so the backend metadata is initialized once.
  mutable std::vector<GatedDeltaExtendPlan> gdn_extend_plans;
  mutable std::vector<PackedNgramPlan> ngram_plans;
  mutable std::vector<QsaExtendPlan> qsa_extend_plans;
  bool capture_scratch = false;
};

} // namespace qvac_grid
