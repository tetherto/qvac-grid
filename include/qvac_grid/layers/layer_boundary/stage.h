#pragma once

#include "qvac_grid/layers/layer_boundary/adapters/attention.h"
#include "qvac_grid/layers/layer_boundary/exit.h"
#include "qvac_grid/layers/layer_boundary/row_transport.h"

namespace qvac_grid::layer_boundary {

// Declarations describe both sides without retaining a neighbouring
// executable stage or its normalization module.
struct InputContract {
  Layout layout;
  std::uint8_t gathered_by_compute = 0;
  Read read = norm_readout();
  bool in_token_order = false;
};
struct EdgeContract {
  OutputContract produced;
  InputContract need;
  Layout residual, residual_to;
  bool residual_joins_sum = false;
  std::optional<bool> arriving_plain_add;
  bool arrives_written = false;
};
// Norm-free declarations for one batch path.
struct VariantEdges {
  EdgeContract incoming, outgoing;
  AttentionInputAdapter attn_input_adapter;
};
struct StageConstruction;

// Construction binds these operations once; execution borrows them and keeps
// all mutable contribution state on ForwardBatch.
struct EntryPath {
  EntryPreparation prepare;
  bool requires_branch_input = false;
  Layout input_rows;
  using InputMove = std::function<ComputeInput(const ReadResult&, ForwardBatch&)>;
  InputMove input_move;
  bool input_gather_declared = false, input_retainable = false;
  AttentionInputAdapter attn_input_adapter;
  std::function<at::Tensor(at::Tensor, ForwardBatch&)> capture_move;
  bool capture_move_allocates = false;
  std::optional<DeclaredSum> declared_sum;
  std::function<bool(const at::Tensor&, ForwardBatch&)> preserves_residual;
  std::function<bool(const at::Tensor&, ForwardBatch&)> capture_preserves_residual;
};

// Entry and producer exit share one variant selection.
struct StagePath {
  EntryPath entry;
  OutputContract output;
  using OutputMove = std::function<std::pair<at::Tensor, at::Tensor>(
      at::Tensor, at::Tensor, ForwardBatch&)>;
  OutputMove output_move;
  bool output_move_completes_sum = false, output_gathers_attn_tp = false;
  bool returns_over_dp = false, writes_at_handoff = false;
  ExitFacts exit;
};
struct StagePlan {
  StagePlan() = default;
  StagePlan(StageKind, ReadNorm, std::map<BatchVariant, VariantEdges>,
            const StageConstruction&);
  std::map<BatchVariant, VariantEdges> edges;
  std::optional<std::map<BatchVariant, Layout>> next_input_rows;
  bool enters_stack = false;
  Layout incoming_residual_rows() const;
  bool input_on_attn_tp_slices() const;
  bool outputs_on_cp_shards(BatchVariant) const;
  Layout fused_input_rows(const ForwardBatch&) const;
  std::tuple<Layout, Layout, Layout> branch_rows(const ForwardBatch&) const;
  ReadNorm norm;
  QkvLatent qkv_latent_func;
  std::map<BatchVariant, StagePath> paths;
  std::function<BatchVariant(const ForwardBatch&)> variant_for;
  bool terminal = false, finishes_directly = false;
  ExitRuntime runtime;
  std::optional<ExitFusions> fusions;
  const StagePath& path_for(const ForwardBatch&) const;
  BatchVariant variant(const ForwardBatch&) const;
};
struct StageDeclaration {
  StageKind kind = StageKind::ATTENTION;
  std::optional<RowTransport> row_transport;
  Read read = norm_readout();
  Update update = plain_add();
  bool sparse = false, terminal = false;
  struct OutputTransform {
    TensorTransform apply;
    bool before_reduce_scatter = false;
  };
  std::optional<OutputTransform> output_transform;
  ProducerReduction reduction = ProducerReduction::EXIT_SCOPED;
  bool gathers_attn_tp_input = false;
  SumGroup tp_group = SumGroup::ATTN_TP;
  std::optional<SumGroup> ordinary_tp_group;
  bool in_token_order = false;
  std::optional<int> dense_tp_size;
  std::optional<ExitRows> exit_rows;
  bool writes_at_handoff = false, output_complete = false, output_on_cp_shards = false;
  TensorTransform attn_tp_gather;
  std::optional<SumImplementation> sum_impl;
  std::shared_ptr<const StageDeclaration> previous, prepared_from;
};
struct StageCall {
  PrepareCall read;
  // owned=true permits retaining storage; false requires a capture to copy.
  using Capture = std::function<void(const at::Tensor&, bool owned)>;
  Capture capture, capture_gathered;
};

// Stage input/capture orchestration. The output-policy and declaration
// factories bind separately; this object never runs compute.
class StageBoundary {
 public:
  StageBoundary(StagePlan, StageDeclaration);
  StageBoundary(const StageBoundary&) = delete;
  StageBoundary& operator=(const StageBoundary&) = delete;
  const StagePlan& plan() const;
  const std::shared_ptr<const StageDeclaration>& declaration() const { return declaration_; }
  bool bound() const { return bool(plan_); }
  const EntryPath& entry(const ForwardBatch&) const;
  ComputeInput prepare(LayerOutput, ForwardBatch&, StageCall = {}) const;
  std::pair<LayerOutput, at::Tensor> capture_output(
      LayerOutput, ForwardBatch&, bool skip_empty = false) const;
  std::shared_ptr<ComputeTransport> transport_context(ForwardBatch&) const;
  using OutputExit = std::variant<MixerExit, FfnExit, std::shared_ptr<TransportExit>>;
  OutputExit exit(ForwardBatch&, const std::any& context = {}) const;
  LayerOutput finish(ProducerOutput, ForwardBatch&, const std::any& context = {}) const;
  LayerOutput complete_now(at::Tensor, ForwardBatch&, bool already_reduced = false,
                           const std::any& context = {}) const;

 private:
  ComputeInput prepare_input(LayerOutput, ForwardBatch&, const EntryPath&,
                            PrepareCall) const;
  friend class LayerStack;
  explicit StageBoundary(std::shared_ptr<const StageDeclaration>);
  std::optional<StagePlan> plan_;
  std::shared_ptr<const StageDeclaration> declaration_;
};
}  // namespace qvac_grid::layer_boundary
