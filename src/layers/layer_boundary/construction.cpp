#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/model_executor/forward_batch.h"

namespace qvac_grid::layer_boundary {
namespace {
template <class T> const T& bound_for(const std::map<BatchVariant, T>& bound,
                                    BatchVariant variant) {
  const auto it = bound.find(variant);
  if (it == bound.end())
    throw std::logic_error("no stage boundary path for the active batch variant");
  return it->second;
}
bool active(const VariantRuntime::Predicate& query, const ForwardBatch& batch) {
  return query && query(batch);
}
}
StagePlan::StagePlan(StageKind kind, ReadNorm read_norm,
    std::map<BatchVariant, VariantEdges> declarations, const StageConstruction& c)
    : edges(std::move(declarations)), next_input_rows(c.next_input_rows),
      enters_stack(c.enters_stack), norm(std::move(read_norm)),
      qkv_latent_func(c.qkv_latent_func),
      terminal(c.terminal), finishes_directly(c.finishes_directly),
      runtime(c.runtime), fusions(c.fusions) {
  if (kind == StageKind::ATTENTION && edges.empty())
    throw std::invalid_argument("an attention stage requires an incoming boundary");
  auto variants = c.variants;
  if (c.attn_context && !variants.input_scattered)
    variants.input_scattered = [](const ForwardBatch&) { return AttnTpContext::input_scattered(); };
  const bool unpadded = edges.contains(BatchVariant::UNPADDED);
  variant_for = [v = std::move(variants), unpadded](const ForwardBatch& batch) {
    if (active(v.sp_active, batch)) return BatchVariant::SEQUENCE_PARALLEL;
    if (active(v.input_scattered, batch)) return BatchVariant::INPUT_SCATTERED;
    if (active(v.batch_shards_over_cp, batch)) return BatchVariant::CONTEXT_PARALLEL;
    if (unpadded && batch.input_ids.size(0) % v.attn_tp_size != 0)
      return BatchVariant::UNPADDED;
    return BatchVariant::ORDINARY;
  };
  const auto carried = kind == StageKind::ATTENTION && c.attn_input_fusions
      ? c.attn_input_fusions(*this, edges.begin()->second.incoming.need.read)
      : std::vector<CarriedFusion>{};
  const auto fused = kind == StageKind::FFN && c.ffn_input_fusions
      ? c.ffn_input_fusions(*this) : std::vector<FfnInputFusion>{};
  for (const auto& [variant, edge] : edges) {
    StagePath path;
    if (c.is_branch) {
      path.entry.requires_branch_input = true;
      path.entry.input_rows = edge.incoming.need.layout;
    } else {
      EntryBinding binding;
      binding.fusions = fused;
      binding.carried_fusions = carried;
      binding.enters_stack = c.enters_stack;
      binding.attn_input_adapter = edge.attn_input_adapter;
      binding.attn_tp_gather = c.attn_tp_gather;
      path.entry = bind_entry(edge.incoming, c.boundary, binding);
      if (const auto it = c.capture_preserves_residual.find(variant);
          it != c.capture_preserves_residual.end() && it->second)
        path.entry.capture_preserves_residual = it->second;
    }
    const auto out = c.finishes_directly ? ExitMove{}
        : bind_exit(edge.outgoing, c.boundary, c.exit_gather);
    path.output = edge.outgoing.produced;
    path.output_move = out.output_move;
    path.output_move_completes_sum = out.output_move_completes_sum;
    path.output_gathers_attn_tp = out.gathers_attn_tp;
    path.returns_over_dp = out.returns_over_dp;
    path.writes_at_handoff = c.writes_at_handoff;
    if (c.has_row_transport)
      path.exit.writes_residual = path.output.update->applied_at_exit || c.writes_at_handoff;
    else
      path.exit = exit_facts(kind, *this, variant, path, c.exit_config);
    paths.emplace(variant, std::move(path));
  }
}
Layout StagePlan::incoming_residual_rows() const {
  return bound_for(edges, BatchVariant::ORDINARY).incoming.residual;
}
bool StagePlan::input_on_attn_tp_slices() const {
  return bound_for(paths, BatchVariant::ORDINARY).entry.input_rows.sharded &
      static_cast<int>(TokenAxis::ATTN_TP);
}
bool StagePlan::outputs_on_cp_shards(BatchVariant variant) const {
  const auto it = edges.find(variant);
  if (it == edges.end()) return false;
  return it->second.outgoing.produced.layout.sharded &
      ~it->second.incoming.need.layout.sharded & static_cast<int>(TokenAxis::ATTN_CP);
}
Layout StagePlan::fused_input_rows(const ForwardBatch& batch) const {
  return next_input_rows ? bound_for(*next_input_rows, variant(batch))
                         : path_for(batch).entry.input_rows;
}
std::tuple<Layout, Layout, Layout> StagePlan::branch_rows(const ForwardBatch& batch) const {
  if (variant(batch) != BatchVariant::ORDINARY)
    throw std::logic_error("branch transport requires ordinary batch rows");
  const auto& edge = bound_for(edges, BatchVariant::ORDINARY);
  return {edge.incoming.need.layout, edge.incoming.residual_to, edge.outgoing.need.layout};
}

std::shared_ptr<StageBoundary> bind_stage(Declaration d, ReadNorm norm,
    const StageConnection& incoming, const StageConnection& outgoing,
    StageConstruction c, const FactoryConfig& config, const StageOptions& options,
    const FinalReadFacts& final_read, bool pipeline_handoff) {
  if (!d || incoming.consumer != d || outgoing.producer != d)
    throw std::invalid_argument("connections do not match the stage declaration");
  if (incoming.entries.size() != outgoing.exits.size())
    throw std::invalid_argument("incoming and outgoing batch variants disagree");
  for (const auto& [v, _] : incoming.entries)
    if (!outgoing.exits.contains(v))
      throw std::invalid_argument("incoming and outgoing batch variants disagree");
  const auto& u = d->update;
  if (pipeline_handoff && !(u->is_plain_add || u->applied_at_exit ||
      (d->writes_at_handoff && d->row_transport)))
    throw std::logic_error("pipeline boundaries require a producer-written residual");
  if (d->row_transport && !d->row_transport->bind)
    throw std::invalid_argument("a local stage requires its compute transport");
  if (d->sum_impl && !d->sum_impl->run)
    throw std::invalid_argument("a local stage requires its custom sum implementation");
  if (d->output_complete && d->sum_impl)
    throw std::invalid_argument("compute-completed output cannot also declare a custom sum");
  if (d->terminal && !(u->is_plain_add || u->applied_at_exit ||
      (final_read.accepts_pending_update && final_read.accepts_pending_update(u))))
    throw std::logic_error("the layer stack ends on an update the final read would apply as a plain add");
  std::map<BatchVariant, VariantEdges> variants;
  for (const auto& [v, edge] : incoming.entries) {
    if (u->applied_at_exit && (edge.produced.layout.sharded & ~edge.need.layout.sharded &
        static_cast<int>(TokenAxis::ATTN_CP)) && !config.cp_gathers_over_attn_cp &&
        !config.enable_cp_tp_group_sharing)
      throw std::logic_error("an update applied at the stage's exit with a gather over attention CP");
    // CP strategy adapters are a separate unfinished component, never silently
    // bind their rows through a TP-only operation.
    if (v == BatchVariant::CONTEXT_PARALLEL)
      throw std::logic_error("context-parallel boundary execution adapters are not bound");
    AttentionInputAdapter adapter;
    if (d->kind == StageKind::ATTENTION && !d->row_transport) {
      if (v == BatchVariant::INPUT_SCATTERED) {
        // Context is worker-owned. The no-hook path needs no model facts and
        // always gathers before attention.
        adapter = [context = c.attn_context, gather = c.boundary.tp_gather](
            ComputeInput h, ForwardBatch& b, const QkvLatent& hook) -> ComputeInput {
          if (!hook) {
            if (!gather) throw std::logic_error("attention input gather is not bound");
            return gather(std::get<at::Tensor>(h), b);
          }
          if (!context) throw std::logic_error("attention context is not bound");
          return attn_input_scattered(std::move(h), b, hook, gather, *context);
        };
      } else {
        adapter = [gather = c.boundary.tp_gather](ComputeInput h, ForwardBatch& b,
                                                const QkvLatent& hook) {
          return attn_input_default(std::move(h), b, hook, gather);
        };
      }
    }
    variants.emplace(v, VariantEdges{edge, outgoing.exits.at(v), std::move(adapter)});
  }
  c.enters_stack = !incoming.producer;
  c.is_branch = bool(d->prepared_from);
  c.terminal = d->terminal; c.writes_at_handoff = d->writes_at_handoff;
  c.has_row_transport = bool(d->row_transport);
  c.attn_tp_gather = d->attn_tp_gather;
  c.exit_gather = outgoing.consumer ? outgoing.consumer->attn_tp_gather : final_read.attn_tp_gather;
  c.finishes_directly = d->kind == StageKind::ATTENTION && d->reduction == ProducerReduction::ALWAYS_PARTIAL;
  c.next_input_rows.reset();
  if (d->kind == StageKind::ATTENTION && outgoing.consumer) {
    c.next_input_rows.emplace();
    for (const auto& [v, edge] : outgoing.entries) c.next_input_rows->emplace(v, input_rows(edge));
  }
  c.qkv_latent_func = options.qkv_latent_func;
  c.fusions = options.fusions;
  c.attn_input_fusions = options.attn_input_fusions;
  c.ffn_input_fusions = options.ffn_input_fusions;
  return std::make_shared<StageBoundary>(StagePlan(d->kind, std::move(norm), std::move(variants), c), *d);
}
}  // namespace qvac_grid::layer_boundary
