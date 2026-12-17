#pragma once

#include "qvac_grid/layers/layer_boundary/ops.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <memory>

namespace qvac_grid {

class NcclGroup;
class PackageKernels;
struct ForwardBatch;
struct SpeculativeDpStep;
enum class ForwardMode : std::int32_t;

// The worker-owned attention-DP state Qwen4Exp's forwards borrow: the topology,
// the TP and attention-TP groups and the kernel package the DP row transports
// launch. Set before the first forward; unset at attention DP 1.
struct QwenDpAttention {
  DpAttentionConfig config;
  std::shared_ptr<NcclGroup> tp, attn_tp;
  const PackageKernels* kernels = nullptr;
};

// The attention-DP facts of one MLP-synchronized Qwen4Exp forward: the batch's
// global counts and this shard's MLP-synchronized row count. Row moves are the
// shared layer_boundary operations; every tensor stays owned by the forward,
// and the batch must outlive it.
class QwenDpRows final {
 public:
  // `local_rows`: this shard's MLP-synchronized row count (the eager batch's
  // padded input rows, or a DP decode graph's bucket).
  QwenDpRows(ForwardBatch& batch, const QwenDpAttention& dp, std::int64_t local_rows);
  QwenDpRows(const QwenDpRows&) = delete;
  QwenDpRows& operator=(const QwenDpRows&) = delete;

  // The embedding lookup / FFN boundary entry: this shard's rows (at most its
  // MLP-synchronized count; the padding tail enters as zeros) in the global DP
  // buffer, replicated on every rank (dp_gather_replicate).
  [[nodiscard]] at::Tensor gather(const at::Tensor& local) const;
  // The embedding lookup exit: this shard's first `rows` rows of a replicated
  // global tensor (dp_scatter).
  [[nodiscard]] at::Tensor scatter(const at::Tensor& global, std::int64_t rows) const;
  // All-reduce over the TP group, then this shard's first `rows` rows (the FFN
  // exit of an "ar" boundary: the MOE_OUTPUT sum, then this shard's rows).
  [[nodiscard]] at::Tensor all_reduce_scatter(at::Tensor global, std::int64_t rows) const;

  [[nodiscard]] ForwardBatch& batch() const noexcept { return *batch_; }
  [[nodiscard]] std::int64_t local_rows() const noexcept { return context_.local_buffer_len; }
  [[nodiscard]] const QwenDpAttention& dp() const noexcept { return *dp_; }

 private:
  ForwardBatch* batch_;
  const QwenDpAttention* dp_;
  layer_boundary::RowContext context_;
};

// The MLP-synchronized counts of one speculative phase of a DP round, over the
// phase's spec input: `requests` local requests of `width` rows; `draft` marks
// an EagleDraftInput (never relabeled).
// Native attention runs the real rows; the returned batch only sizes the DP
// row transports (its padded input rows) and the logits exchange.
[[nodiscard]] ForwardBatch qwen_dp_phase_batch(
    const QwenDpAttention& dp, const SpeculativeDpStep& step, const at::Device& device,
    ForwardMode mode, std::int64_t width, bool draft, std::int64_t requests,
    bool can_run_graph = false);
// The same for the draft prefill of a DP round: the step's token and logits-row
// counts of an extend over `tokens` rows.
[[nodiscard]] ForwardBatch qwen_dp_prefill_batch(
    const QwenDpAttention& dp, const SpeculativeDpStep& step, const at::Device& device,
    std::int64_t tokens);

}  // namespace qvac_grid
