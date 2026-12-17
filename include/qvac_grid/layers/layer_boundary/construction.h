#pragma once

#include "qvac_grid/layers/layer_boundary/boundary.h"

namespace qvac_grid::layer_boundary {
// Worker/batch facts: forward flags, attention context and whether a batch
// shards over context parallelism. These queries never retain invocation state.
struct VariantRuntime {
  using Predicate = std::function<bool(const ForwardBatch&)>;
  Predicate sp_active, input_scattered, batch_shards_over_cp;
  int attn_tp_size = 1;
};
struct StageConstruction {
  BoundaryRuntime boundary;
  std::shared_ptr<const AttnTpContext> attn_context;
  QkvLatent qkv_latent_func;
  ExitRuntime runtime;
  ExitConfig exit_config;
  VariantRuntime variants;
  bool enters_stack = false, is_branch = false, terminal = false;
  bool writes_at_handoff = false, has_row_transport = false;
  bool finishes_directly = false;
  // Providers select existing backend kernels once for this consumer. They
  // must return callbacks with their own bindings, not references to the
  // movable plan under construction.
  std::function<std::vector<CarriedFusion>(const StagePlan&, Read)> attn_input_fusions;
  std::function<std::vector<FfnInputFusion>(const StagePlan&)> ffn_input_fusions;
  std::optional<ExitFusions> fusions;
  TensorTransform attn_tp_gather, exit_gather;
  std::optional<std::map<BatchVariant, Layout>> next_input_rows;
  std::map<BatchVariant, std::function<bool(const at::Tensor&, ForwardBatch&)>> capture_preserves_residual;
};
}  // namespace qvac_grid::layer_boundary
