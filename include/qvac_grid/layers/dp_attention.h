#pragma once

#include "qvac_grid/distributed/parallel_topology.h"
#include <ATen/ATen.h>
#include <cstdint>
#include <functional>
#include <span>
#include <optional>
#include <vector>

namespace qvac_grid {
class PackageKernels;
class NcclGroup;
struct ForwardBatch;

// All-gather of one int64 over the TP CPU group: every TP rank's value in
// TP-rank order, on the host (no device sync).
using TpCpuAllGather = std::function<std::vector<std::int64_t>(std::int64_t)>;

// Per-worker configuration, derived from the published topology, checkpoint
// and backend; never a user-facing knob.
struct DpAttentionConfig {
  ParallelTopology topology{1};
  std::int64_t tp_rank = 0;
  std::int64_t hidden_size = 0;
  at::ScalarType dtype = at::kBFloat16;
  bool max_len_with_idle = false;
  bool force_max_len = false;
  // A speculative algorithm is set: the custom all-reduce SUM_LEN decode
  // shortcut is off.
  bool speculative = false;
  // This runner's model has recurrent (mamba-like) layers: its verify batches
  // keep their layout and an idle shard runs TARGET_VERIFY over padding rows.
  // A draft without recurrent layers: false.
  bool hybrid_ssm = false;
  bool fused_moe_finalize = false;
  std::optional<double> tbo_threshold;
  std::int64_t tbo_chunk_size = 0;
};
enum class DpPaddingMode { MAX_LEN = 1, SUM_LEN = 2 };

// The attention-DP facts one MLP-synchronized forward hands its layers:
// groups, configuration and kernels borrowed from the worker, the batch from
// the forward. local_rows is this shard's MLP-synchronized (padded) row count.
struct DpAttentionRows {
  ForwardBatch* batch = nullptr;
  const DpAttentionConfig* config = nullptr;
  NcclGroup* tp = nullptr;
  NcclGroup* attn_tp = nullptr;
  const PackageKernels* kernels = nullptr;
  std::int64_t local_rows = 0;
};
[[nodiscard]] DpPaddingMode get_dp_padding_mode(
    bool is_extend_in_batch, std::span<const std::int64_t> counts,
    const DpAttentionConfig&, std::int64_t custom_all_reduce_max_bytes = 0);

[[nodiscard]] DpPaddingMode get_dp_padding_mode_in_cuda_graph(
    std::span<const std::int64_t> counts, const DpAttentionConfig&,
    std::int64_t custom_all_reduce_max_bytes = 0);

// The request rows ForwardBatch::prepare_mlp_sync_batch leaves on this shard
// for a non-extend speculative window of uniform `width` (tokens = width *
// requests aligned to attention TP, padded per the DP padding mode; bs =
// tokens // num_tokens_per_req). A worker that builds the window with these
// rows up front gives padding rows ordinary per-request metadata.
[[nodiscard]] std::int64_t speculative_dp_padded_requests(
    std::span<const std::int64_t> requests, std::int64_t width, const DpAttentionConfig&,
    std::int64_t custom_all_reduce_max_bytes = 0);

// Which rows of a non-extend batch of whole request windows (decode, target
// verify, draft, idle) belong to a live request: int64 [num_tokens, 1], 1
// for live rows, 0 for the rows MLP synchronization, a CUDA graph bucket or
// an idle shard pads in. Padding rows carry the reserved request slot 0,
// which ReqToTokenPool never allocates, so the mask also holds inside a
// replayed graph. Undefined for extend/mixed batches or when the rows are
// not whole windows.
[[nodiscard]] at::Tensor dp_uniform_live_rows(const ForwardBatch&);

// Values are kernel arguments, never a CUDA H2D copy queued behind bulk
// transfers. CPU takes an ordinary copy.
void write_dp_token_counts(at::Tensor&, std::span<const std::int64_t>,
                           const PackageKernels*);

// One-node DP row transports. Groups/package are borrowed from the worker;
// storage is owned by the caller and ForwardBatch. MAX_LEN gather may
// overwrite local_tokens through an in-place reduce-scatter.
std::pair<at::Tensor, at::Tensor> get_dp_local_info(ForwardBatch&, const DpAttentionConfig&);
void dp_gather_partial(at::Tensor& global_tokens, at::Tensor& local_tokens,
    ForwardBatch&, const DpAttentionConfig&, NcclGroup& tp, NcclGroup& attn_tp,
    const PackageKernels*);
void dp_gather_replicate(at::Tensor& global_tokens, at::Tensor& local_tokens,
    ForwardBatch&, const DpAttentionConfig&, NcclGroup& tp, NcclGroup& attn_tp,
    const PackageKernels*);
void dp_scatter(at::Tensor& local_tokens, const at::Tensor& global_tokens,
    ForwardBatch&, const DpAttentionConfig&, const PackageKernels*);
void dp_reduce_scatter_tensor(at::Tensor& output, at::Tensor& input,
    const DpAttentionConfig&, NcclGroup& tp, NcclGroup& attn_tp);
}  // namespace qvac_grid
