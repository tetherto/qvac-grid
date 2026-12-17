#pragma once

#include <optional>
#include <vector>

#include "qvac_grid/layers/dp_attention.h"
#include "qvac_grid/model_executor/two_batch_overlap.h"

#include <ATen/ATen.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace qvac_grid {
class NcclGroup;
class PackageKernels;
class DpRowTransport;
struct ForwardBatch;
class DeepseekV4LayerCall;

// The attention-DP facts of one forward (the forward batch with its gathered
// `input_ids_global`). Groups, configuration and kernels are borrowed from the
// worker; the batch from the forward that binds them.
struct DeepseekV4DpRows : DpAttentionRows {
  at::Tensor input_ids_global;
  std::shared_ptr<TwoBatchOverlap> two_batch;
  // MAX_LEN gathers of whole request windows: bool [global rows, 1], true for
  // the MLP-sync padding rows (dp_uniform_live_rows of each shard, gathered
  // with the ids). Undefined when the gather has no such padding.
  at::Tensor moe_padding_rows;
  // The worker's DP row transport for MAX_LEN forwards with attention TP 1
  // (null otherwise): the MoE gather and return over the custom all-reduce
  // planes instead of the NCCL all-gather and all-reduce plus dp_scatter.
  DpRowTransport* row_transport = nullptr;
};

// MoE transport on CUDA without an expert all-to-all: the gathered MoE operand
// of one layer and the return of its TP-summed output to this shard's rows.
class DeepseekV4MoeTransport {
 public:
  at::Tensor input;
  at::Tensor input_ids;
  // The gathered operand's MLP-sync padding rows (DeepseekV4DpRows::
  // moe_padding_rows), excluded from routed-expert dispatch; their output
  // rows are discarded by the return. Undefined without such padding.
  at::Tensor padding_rows;
  // The MoE output with its TP sum still owed: all-reduce, then this
  // shard's rows (dp_scatter after a DP gather).
  [[nodiscard]] at::Tensor return_output(at::Tensor output) const;
  [[nodiscard]] at::Tensor return_output(at::Tensor output, bool use_tp_moe) const;

  // Both partials belong to this layer. The equal-slot NCCL return may
  // consume the routed allocation and return a view of its local slot.
  [[nodiscard]] at::Tensor return_sharded_output(at::Tensor routed, const at::Tensor& shared,
                                                 bool use_tp_moe) const;

  // The same return for routed rows whose finalize is deferred:
  // `finish(shared, destination)` stores the routed partial plus `shared`
  // into `destination` when it is defined and the method can write there,
  // else into a tensor it allocates, and returns the tensor it wrote. Where
  // the return is the ring-ordered sum over the pull plane, the destination
  // is this rank's staging memory there, which saves the staging copy.
  using FinishSharded = std::function<at::Tensor(const at::Tensor& shared, const at::Tensor& destination)>;
  [[nodiscard]] at::Tensor return_sharded_deferred(const FinishSharded& finish, const at::Tensor& shared,
                                                   bool use_tp_moe) const;

 private:
  friend class DeepseekV4LayerCall;
  const std::function<void(at::Tensor&)>* tp_all_reduce_ = nullptr;
  const DeepseekV4DpRows* rows_ = nullptr;
  std::int64_t source_rows_ = 0;
};

// One decoder layer's call and the attention and MoE transports it binds.
// Without DP rows (attention DP 1) the attention sum is the TP all-reduce and
// the MoE keeps its source rows: the TP-only stage plan.
class DeepseekV4LayerCall {
 public:
  using Reduce = std::function<void(at::Tensor&)>;
  DeepseekV4LayerCall() = default;
  template <typename F, typename = std::enable_if_t<
      !std::is_same_v<std::decay_t<F>, DeepseekV4LayerCall> &&
      std::is_invocable_v<F&, at::Tensor&>>>
  DeepseekV4LayerCall(F&& tp_all_reduce)  // NOLINT(google-explicit-constructor)
      : tp_all_reduce_(std::forward<F>(tp_all_reduce)) {}
  // Attention TP is a TP subgroup; `rows` carries the forward's DP facts.
  DeepseekV4LayerCall(Reduce tp_all_reduce, Reduce attn_tp_all_reduce,
                      std::shared_ptr<const DeepseekV4DpRows> rows);

  explicit operator bool() const noexcept { return static_cast<bool>(tp_all_reduce_); }
  // The full-TP sum (vocab-parallel embedding and other TP-wide partials).
  void operator()(at::Tensor& tensor) const { tp_all_reduce_(tensor); }
  // Attention's partial output summed over attention TP.
  void finish_attention(at::Tensor& output) const;
  // Bind the layer's local MoE operand (and token ids for hash routing); a DP
  // gather when attention is data parallel.
  [[nodiscard]] DeepseekV4MoeTransport bind_moe(const at::Tensor& local,
                                                const at::Tensor& input_ids) const;
  // A full extend round's MoE transport without gathering the operand: each
  // of `parts` (rows aligned with `local`) is gathered instead, into
  // `gathered`; the transport's input is an uninitialized placeholder of the
  // gathered BF16 shape. Empty when the round does not take the all_gatherv
  // path.
  // Whether bind_moe_parts takes this round; decided from global state only.
  [[nodiscard]] bool moe_parts_eligible() const;
  [[nodiscard]] std::optional<DeepseekV4MoeTransport> bind_moe_parts(
      const at::Tensor& local, const std::vector<at::Tensor>& parts,
      std::vector<at::Tensor>& gathered) const;
  [[nodiscard]] const DeepseekV4DpRows* dp_rows() const noexcept { return rows_.get(); }

 private:
  Reduce tp_all_reduce_;
  Reduce attn_tp_all_reduce_;
  std::shared_ptr<const DeepseekV4DpRows> rows_;
};

// Attention DP of a DeepSeek target (V4 and V4.1 share it):
// the worker's TP and attention-TP groups and the package kernels the DP row
// transports launch. Set before the first forward.
struct DeepseekV4DpAttention {
  DpAttentionConfig config;
  std::shared_ptr<NcclGroup> tp, attn_tp;
  const PackageKernels* kernels = nullptr;
  // DpRowTransport::make over `tp` (null when the group or package cannot
  // run it); used by MAX_LEN forwards with attention TP 1.
  std::shared_ptr<DpRowTransport> row_transport;
};

// The layer call of one MLP-synchronized forward under attention DP (the
// forward batch with its gathered input_ids_global): an eager batch, or a DP
// decode graph's static capture batch. `batch`'s input_ids hold this shard's
// MLP-synchronized rows; it is borrowed and must outlive the forward.
// `gate_ids` (default: the batch's input_ids, same rows) are the token ids the
// hash/vision gates read, gathered once.
[[nodiscard]] DeepseekV4LayerCall make_deepseek_v4_dp_layer_call(
    ForwardBatch& batch, const DeepseekV4DpAttention& dp,
    std::function<void(at::Tensor&)> tp_all_reduce, const at::Tensor& gate_ids = {});
// The late layers' call after enter_late_layer_dp:
// `local_rows` tail rows per shard; `gate_ids` (the tail's ids,
// gathered in the late layout) only when the gates read token ids.
[[nodiscard]] DeepseekV4LayerCall make_deepseek_v4_late_dp_layer_call(
    ForwardBatch& batch, const DeepseekV4DpAttention& dp,
    std::function<void(at::Tensor&)> tp_all_reduce, std::int64_t local_rows,
    const at::Tensor& gate_ids = {});

}  // namespace qvac_grid
