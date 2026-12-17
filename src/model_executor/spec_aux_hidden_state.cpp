#include "qvac_grid/model_executor/spec_aux_hidden_state.h"
#include <limits>
#include <stdexcept>

namespace qvac_grid {
SpecAuxHiddenStateConfig resolve_dflash_aux_hidden_state(
    bool is_dflash, bool is_draft_worker,
    const std::function<DFlashDraftConfig()>& load,
    std::optional<std::int64_t> target_layers, std::int64_t loops,
    const std::function<void(const std::string&)>& warning) {
  SpecAuxHiddenStateConfig result;
  if (!is_dflash || is_draft_worker) return result;
  const auto draft = load();
  const auto draft_layers = draft.require_num_layers();
  if (!target_layers)
    throw std::invalid_argument("Block-draft-with-target-kv spec requires target num_hidden_layers "
        "in config. Got target=None.");
  std::int64_t layers;
  if (__builtin_mul_overflow(*target_layers, loops, &layers))
    throw std::overflow_error("DFLASH target layer count exceeds int64");
  if (draft.num_target_layers && *draft.num_target_layers != layers && warning)
    warning("Draft config num_target_layers=" + std::to_string(*draft.num_target_layers) +
        " differs from runtime target num_hidden_layers=" + std::to_string(layers) +
        "; selecting capture layers based on the runtime target model.");
  result.dflash_target_layer_ids = draft.resolve_target_layer_ids(layers, draft_layers);
  result.dflash_use_aux_hidden_state = true;
  result.dflash_draft_num_layers = draft_layers;
  result.draft_kv_num_layers = draft_layers;
  return result;
}
}  // namespace qvac_grid
