#pragma once

#include "qvac_grid/speculative/dflash_utils.h"
#include <functional>

namespace qvac_grid {
// ModelRunner-owned auxiliary hidden-state capture config. Model hooks
// translate these layer-output IDs to their own capture points.
struct SpecAuxHiddenStateConfig {
  bool dflash_use_aux_hidden_state = false;
  std::optional<std::int64_t> dflash_draft_num_layers, draft_kv_num_layers;
  std::vector<std::int64_t> dflash_target_layer_ids;
};

// Resolves the DFLASH auxiliary hidden-state capture. Checkpoint I/O stays
// lazy; draft runners and feature-off targets never load auxiliary metadata.
SpecAuxHiddenStateConfig resolve_dflash_aux_hidden_state(
    bool is_dflash, bool is_draft_worker,
    const std::function<DFlashDraftConfig()>& load_draft_config,
    std::optional<std::int64_t> target_num_layers, std::int64_t num_loops = 1,
    const std::function<void(const std::string&)>& warning = {});
}  // namespace qvac_grid
