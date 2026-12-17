#pragma once

#include "qvac_grid/layers/layer_boundary/output.h"
#include <any>
#include <optional>

namespace qvac_grid { struct ForwardBatch; }
namespace qvac_grid::layer_boundary {
struct ComputeTransportBinding;
// Producer-owned operation, independent of a consumer's read. Closures retain
// invocation state until consumption.
struct ResidualUpdate {
  bool is_plain_add = false;
  bool applied_at_exit = false;
  bool outlives_layer = false;
  bool writes_stream = false;
  bool quantized_sum = false;
  std::function<at::Tensor(at::Tensor, at::Tensor)> update;
  TensorTransform slice_residual_attn_tp;
  TensorTransform gather_residual_attn_tp;
  std::function<std::shared_ptr<const ResidualUpdate>(ForwardBatch&, const std::any&)> bind;
  std::shared_ptr<const ResidualUpdate> replay_update;
};
using Update = std::shared_ptr<const ResidualUpdate>;
Update plain_add(std::shared_ptr<NcclGroup> attn_tp = {});
Update bind_update(Update, ForwardBatch&, const std::any& context = {});

struct DeclaredSum {
  std::shared_ptr<NcclGroup> group;
  TensorTransform complete_sum;
  // Preserve the declaration identity even when logical groups alias the same
  // communicator (for example attention TP and TP with attention DP1).
  std::optional<SumGroup> logical_group;
  at::Tensor complete(at::Tensor) const;
};
using OwedWork = std::variant<std::monostate, DeclaredSum, UnreducedOutput,
                             std::shared_ptr<DeferredFinalize>>;

struct Contribution {
  at::Tensor value;
  Update update;
  OwedWork owed;
  bool has_owed() const;
  ProducerOutput for_boundary() const;
  at::Tensor complete();
  void release();
};
struct OwedOutput { std::shared_ptr<Contribution> contribution; };
using LayerOutput = std::variant<at::Tensor, OwedOutput>;

// Per-forward state, never retained by a model layer.
class ResidualStream {
 public:
  at::Tensor residual;
  std::shared_ptr<Contribution> pending;
  std::shared_ptr<ComputeTransportBinding> transport;

  explicit ResidualStream(at::Tensor residual = {});
  static std::pair<LayerOutput, std::shared_ptr<ResidualStream>> from_handoff(
      at::Tensor hidden, at::Tensor residual, Update);
  at::Tensor write(at::Tensor);
  LayerOutput record(ProducerOutput, Update, std::optional<DeclaredSum> = {});
  void check(const LayerOutput&) const;
  std::pair<ProducerOutput, at::Tensor> input(const LayerOutput&) const;
  at::Tensor complete(const LayerOutput&);
  at::Tensor snapshot(const LayerOutput&) const;
  std::pair<ProducerOutput, at::Tensor> export_output(const LayerOutput&, bool takes_handoff = false);
  void clear();
};

// Access storage without reading/completing a partial.
at::Tensor buffer(const LayerOutput&);

namespace residual_batch {
void start(ForwardBatch&);
ResidualStream& stream_of(ForwardBatch&);
void clear(ForwardBatch&);
at::Tensor set_written(at::Tensor, ForwardBatch&);
at::Tensor written_residual(ForwardBatch&);
at::Tensor complete_output(const LayerOutput&, ForwardBatch&);
LayerOutput take_output(const LayerOutput&, ForwardBatch&);
at::Tensor snapshot(const LayerOutput&, ForwardBatch&);
at::Tensor add_to_output(const LayerOutput&, ForwardBatch&, const at::Tensor& extra);
at::Tensor fold(const LayerOutput&, ForwardBatch&);

struct ReplayHandoff {
  at::Tensor value, residual;
  Update update;
  bool written = false;
};
ReplayHandoff export_replay_handoff(const LayerOutput&, ForwardBatch&);
LayerOutput import_replay_handoff(const ReplayHandoff&, ForwardBatch&, const std::any& context = {});

// The norm receives the actual output/residual pair, preserving fused
// accumulation. Capture borrows its updated residual; it must copy to retain.
using FinalNorm = std::function<std::pair<at::Tensor, at::Tensor>(at::Tensor, at::Tensor)>;
using Capture = std::function<void(const at::Tensor&)>;
using FinalizeNorm = std::function<std::pair<at::Tensor, at::Tensor>(
    std::shared_ptr<DeferredFinalize>, at::Tensor)>;
at::Tensor final_norm(const LayerOutput&, ForwardBatch&, const FinalNorm&,
                      const Capture& = {}, const FinalizeNorm& = {}, bool skip_empty = false);
}  // namespace residual_batch
}  // namespace qvac_grid::layer_boundary
