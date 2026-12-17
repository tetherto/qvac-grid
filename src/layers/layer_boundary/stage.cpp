#include "qvac_grid/layers/layer_boundary/stage.h"
#include "qvac_grid/model_executor/forward_batch.h"

namespace qvac_grid::layer_boundary {
BatchVariant StagePlan::variant(const ForwardBatch& batch) const {
  return variant_for ? variant_for(batch) : BatchVariant::ORDINARY;
}
const StagePath& StagePlan::path_for(const ForwardBatch& batch) const {
  const auto it = paths.find(variant(batch));
  if (it == paths.end()) throw std::logic_error("stage has no bound path for the batch's row layout");
  return it->second;
}
StageBoundary::StageBoundary(StagePlan plan, StageDeclaration declaration)
    : plan_(std::move(plan)), declaration_(std::make_shared<const StageDeclaration>(std::move(declaration))) {}
StageBoundary::StageBoundary(std::shared_ptr<const StageDeclaration> declaration)
    : declaration_(std::move(declaration)) {}
const StagePlan& StageBoundary::plan() const {
  if (!plan_) throw std::logic_error("stage boundary used before its layer stack closed");
  return *plan_;
}
const EntryPath& StageBoundary::entry(const ForwardBatch& batch) const {
  return plan().path_for(batch).entry;
}

ComputeInput StageBoundary::prepare_input(LayerOutput hidden, ForwardBatch& batch,
    const EntryPath& path, PrepareCall call) const {
  if (path.requires_branch_input)
    throw std::logic_error("a prepared branch must enter through branch_input, not prepare");
  auto& stream = residual_batch::stream_of(batch);
  if (!stream.pending && !stream.residual.defined() && path.declared_sum)
    hidden = stream.record(std::get<at::Tensor>(hidden), plain_add(), path.declared_sum);
  if (stream.pending) {
    call.update = stream.pending->update;
    call.pending = stream.pending;
  }
  if (!stream.pending && stream.residual.defined()) call.written = true;
  auto [value, residual] = stream.input(hidden);
  auto result = run_entry(path.prepare, std::move(value), residual, batch, plan().norm, call);
  auto input = path.input_move ? path.input_move(result, batch) : result.input;
  if (path.attn_input_adapter) input = path.attn_input_adapter(std::move(input), batch, plan().qkv_latent_func);
  stream.write(result.residual);
  if (declaration_->row_transport)
    input = bind_transport(this, *declaration_->row_transport, plan().variant(batch),
                           std::get<at::Tensor>(input), batch, call.read_context);
  return input;
}

ComputeInput StageBoundary::prepare(LayerOutput hidden, ForwardBatch& batch, StageCall call) const {
  auto& stream = residual_batch::stream_of(batch);
  if (declaration_->kind == StageKind::FFN)
    return prepare_input(std::move(hidden), batch, entry(batch), std::move(call.read));
  const bool capture_before = call.capture &&
      ((!stream.residual.defined() && !stream.pending) ||
       call.read.options.post_residual_addition.defined());
  if (call.capture) {
    hidden = stream.complete(hidden);
    if (capture_before) {
      auto [output, previous] = stream.export_output(hidden);
      const auto& value = std::get<at::Tensor>(output);
      call.capture(previous.defined() ? value + previous : value, previous.defined());
    }
  }
  const auto& path = entry(batch);
  auto input = prepare_input(std::move(hidden), batch, path, std::move(call.read));
  if (call.capture && !capture_before) {
    auto value = stream.residual;
    if (path.capture_move) value = path.capture_move(value, batch);
    const bool owned = path.capture_move_allocates ||
        (!path.capture_move && path.capture_preserves_residual &&
         path.capture_preserves_residual(value, batch));
    call.capture(value, owned);
  }
  if (call.capture_gathered) {
    const auto residual = stream.residual;
    const auto gathered = path.input_move
        ? std::get<at::Tensor>(path.input_move({residual, {}, false}, batch)) : residual;
    const bool owned = path.input_retainable ||
        (!path.input_move && path.capture_preserves_residual &&
         path.capture_preserves_residual(residual, batch));
    call.capture_gathered(gathered, owned);
  }
  return input;
}

std::pair<LayerOutput, at::Tensor> StageBoundary::capture_output(
    LayerOutput hidden, ForwardBatch& batch, bool skip_empty) const {
  auto& stream = residual_batch::stream_of(batch);
  if (skip_empty) {
    const auto storage = buffer(hidden);
    if (storage.defined() && storage.size(0) == 0) return {hidden, {}};
  }
  if (!stream.pending || !std::holds_alternative<DeclaredSum>(stream.pending->owed))
    hidden = stream.complete(hidden);
  return {hidden, stream.snapshot(hidden)};
}
std::shared_ptr<ComputeTransport> StageBoundary::transport_context(ForwardBatch& batch) const {
  return layer_boundary::transport_context(this, batch);
}
StageBoundary::OutputExit StageBoundary::exit(ForwardBatch& batch, const std::any& context) const {
  if (declaration_->row_transport) {
    const auto& path = plan().path_for(batch);
    return std::make_shared<TransportExit>(this, batch, path.output.update,
        path.exit.writes_residual, plan().runtime.resolve, context);
  }
  if (declaration_->kind == StageKind::FFN) return FfnExit(ExitPolicy(plan()), batch, context);
  return MixerExit(ExitPolicy(plan()), batch, context);
}
LayerOutput StageBoundary::finish(ProducerOutput hidden, ForwardBatch& batch,
                                  const std::any& context) const {
  if (declaration_->row_transport) {
    auto scope = std::get<std::shared_ptr<TransportExit>>(exit(batch, context));
    LayerOutput output;
    scope->run([&](auto& e) { output = e.finish(hidden); });
    return output;
  }
  if (declaration_->kind == StageKind::ATTENTION && plan().finishes_directly) {
    const auto& produced = plan().path_for(batch).output;
    TensorTransform completion;
    if (produced.sum_impl)
      completion = [run = produced.sum_impl->run, &batch](auto h) { return run(h, batch); };
    std::optional<DeclaredSum> owed;
    if (produced.always_partial) {
      owed = ExitPolicy(plan()).declared_sum(*produced.group);
      owed->complete_sum = completion;
    } else if (completion) hidden = completion(std::get<at::Tensor>(hidden));
    return residual_batch::stream_of(batch).record(hidden,
        bind_update(produced.update, batch, context), owed);
  }
  if (declaration_->kind == StageKind::FFN && plan().fusions)
    throw std::logic_error("an FFN whose boundary has fusions finishes through exit()");
  auto output = exit(batch, context);
  if (auto* ffn = std::get_if<FfnExit>(&output)) return ffn->finish(hidden);
  return std::get<MixerExit>(output).finish(std::get<at::Tensor>(hidden));
}
LayerOutput StageBoundary::complete_now(at::Tensor hidden, ForwardBatch& batch,
    bool already_reduced, const std::any& context) const {
  return ExitPolicy(plan()).complete_now(hidden, residual_batch::stream_of(batch),
                                       batch, already_reduced, context);
}
}  // namespace qvac_grid::layer_boundary
