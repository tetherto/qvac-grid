#pragma once

#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/layers/layer_boundary/layout.h"

namespace qvac_grid { class DpRowTransport; }
namespace qvac_grid::layer_boundary {
// Explicit per-forward row context, not a process-wide runtime context. Worker
// groups and package outlive this borrowed per-forward view. Local capacity is
// the padded attention input length, not a device scalar readback.
struct RowContext {
  const DpAttentionConfig& config;
  NcclGroup& tp;
  NcclGroup& attn_tp;
  const PackageKernels* kernels;
  std::int64_t local_buffer_len;
  // The worker's DpRowTransport over `tp`, if any (borrowed).
  DpRowTransport* row_transport = nullptr;
};

at::Tensor attn_tp_gather(const at::Tensor&, const RowContext&);
at::Tensor attn_tp_reduce_scatter(at::Tensor, const RowContext&);
std::pair<at::Tensor, at::Tensor> tp_reduce_scatter(
    at::Tensor, at::Tensor residual, const RowContext&);
std::pair<at::Tensor, at::Tensor> tp_slice(
    const at::Tensor&, at::Tensor residual, const RowContext&);
at::Tensor dp_gather(at::Tensor, ForwardBatch&, const RowContext&);
at::Tensor dp_gather_sum(at::Tensor, ForwardBatch&, const RowContext&);
enum class DpReturn { SCATTER, REDUCE_SCATTER, REDUCE_SCATTERV };
at::Tensor to_dp_local(DpReturn, at::Tensor, ForwardBatch&, const RowContext&);
at::Tensor all_reduce_to_dp_local(NcclGroup&, at::Tensor, ForwardBatch&, const RowContext&);
// The FFN input's attention-DP gather (dp_gather, or dp_gather_sum when
// `partial`) with one TP rank per DP shard: equal MAX_LEN slots ride the
// DpRowTransport pull all-gather (the result is then a view of the
// transport's buffer, valid until its next gather); a large extend SUM_LEN
// gather is an all_gatherv. Both are pure data movement; everything else
// keeps the existing gather.
at::Tensor dp_gather_input(at::Tensor, ForwardBatch&, const RowContext&, bool partial);
// The FFN output's MAX_LEN attention-DP return (ExitDpStep::REDUCE_SCATTER):
// the DpRowTransport reduce-scatter where the TP all-reduce would run the
// custom 2shot_pull (rows bit-identical to all-reduce + dp_scatter); the
// all-reduce + dp_scatter itself within the all-reduce's size-invariant
// range; above it the NCCL reduce-scatter (dp_reduce_scatter_tensor).
at::Tensor dp_reduce_scatter_return(at::Tensor, ForwardBatch&, const RowContext&);
at::Tensor move_rows(at::Tensor, Layout rows, Layout to, ForwardBatch&, const RowContext&);
}  // namespace qvac_grid::layer_boundary
