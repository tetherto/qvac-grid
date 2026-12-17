#pragma once

#include "qvac_grid/layers/layer_boundary/stage.h"
#include "qvac_grid/layers/layer_boundary/ops.h"

namespace qvac_grid::layer_boundary {
struct FfnInputFusion {
  SumGroup completes;
  ReduceUpdateRead::FusedNorm run;
  std::function<bool(const at::Tensor&, ForwardBatch&)> preserves_residual;
};
// Worker-owned runtime operations. Explicit bindings, not a process-wide
// runtime context, use existing row/collective implementations.
struct BoundaryRuntime : DpReadRuntime {
  int tp_size = 1, tp_rank = 0, attn_tp_size = 1;
  SumGroupResolver resolve;
  std::function<at::Tensor(at::Tensor, ForwardBatch&)> attn_reduce_scatter;
  std::function<void(at::Tensor, at::Tensor, ForwardBatch&)> attn_gather_into;
  std::function<at::Tensor(at::Tensor, ForwardBatch&)> tp_gather;
  StagePath::OutputMove tp_reduce_scatter, tp_slice;
  std::function<at::Tensor(at::Tensor, Layout, Layout, ForwardBatch&)> move_rows;
};
// `row_transport` (optional, over `tp`) carries the FFN input's MAX_LEN DP
// gather where it applies (dp_gather_input).
BoundaryRuntime make_boundary_runtime(DpAttentionConfig,
    std::shared_ptr<NcclGroup> tp, std::shared_ptr<NcclGroup> attn_tp,
    const PackageKernels*, SumGroupResolver,
    decltype(BoundaryRuntime::sum), std::shared_ptr<DpRowTransport> row_transport = {});
// Logical groups retain distinct identities even when some worker
// communicators alias. An absent group is never replaced by TP.
SumGroupResolver make_sum_group_resolver(std::shared_ptr<NcclGroup> tp,
    std::shared_ptr<NcclGroup> attn_tp, std::shared_ptr<NcclGroup> moe_output,
    std::shared_ptr<NcclGroup> attn_cp = {});
// Same bound communication backend as the input boundary. Only immutable
// worker state is retained; output capacity and token votes are per-forward.
// `row_transport` (optional, over `tp`) carries the MAX_LEN reduce-scatter
// return where it applies (dp_reduce_scatter_return).
ExitRuntime make_exit_runtime(DpAttentionConfig,
    std::shared_ptr<NcclGroup> tp, std::shared_ptr<NcclGroup> attn_tp,
    const PackageKernels*, SumGroupResolver,
    decltype(ExitRuntime::sum_output), std::shared_ptr<DpRowTransport> row_transport = {});
struct EntryBinding {
  std::vector<FfnInputFusion> fusions;
  std::vector<CarriedFusion> carried_fusions;
  bool enters_stack = false;
  AttentionInputAdapter attn_input_adapter;
  // An undefined tensor declines before starting communication.
  TensorTransform attn_tp_gather;
};
struct ExitMove {
  StagePath::OutputMove output_move;
  bool output_move_completes_sum = false, returns_over_dp = false,
       gathers_attn_tp = false;
};
Layout input_rows(const EdgeContract&);
EntryPath bind_entry(EdgeContract, const BoundaryRuntime&, const EntryBinding& = {});
ExitMove bind_exit(const EdgeContract&, const BoundaryRuntime&, TensorTransform attn_tp_gather = {});
}  // namespace qvac_grid::layer_boundary
