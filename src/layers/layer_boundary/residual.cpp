#include "qvac_grid/layers/layer_boundary/residual.h"
#include "qvac_grid/layers/layer_boundary/row_transport.h"
#include "qvac_grid/model_executor/forward_batch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include <algorithm>

namespace qvac_grid::layer_boundary {
namespace {
at::Tensor sum(const std::shared_ptr<NcclGroup>& group, at::Tensor value) {
  if (!group) throw std::logic_error("owed output requires a reduction group");
  std::vector<at::Tensor> values{std::move(value)};
  group->all_reduce_sum(values);
  return values.front();
}
}

UnreducedOutput::UnreducedOutput(at::Tensor value, std::shared_ptr<NcclGroup> group,
    TensorTransform local, TensorTransform custom)
    : partial(std::move(value)), group(std::move(group)),
      reduce_to_dp_local(std::move(local)), complete_sum(std::move(custom)) {
  if (complete_sum && reduce_to_dp_local)
    throw std::invalid_argument("choose a custom sum or a DP redistribution");
}
at::Tensor UnreducedOutput::complete() const {
  if (complete_sum) return complete_sum(partial);
  if (reduce_to_dp_local) return reduce_to_dp_local(partial);
  return sum(group, partial);
}
at::Tensor complete_owed(const ProducerOutput& output) {
  if (const auto* value = std::get_if<at::Tensor>(&output)) return *value;
  if (const auto* value = std::get_if<UnreducedOutput>(&output)) return value->complete();
  return std::get<std::shared_ptr<DeferredFinalize>>(output)->complete();
}

Update plain_add(std::shared_ptr<NcclGroup> attn_tp) {
  auto value = std::make_shared<ResidualUpdate>();
  value->is_plain_add = value->outlives_layer = value->quantized_sum = true;
  value->update = [](at::Tensor contribution, at::Tensor residual) {
    contribution.add_(residual);
    return contribution;
  };
  value->slice_residual_attn_tp = [attn_tp](at::Tensor residual) {
    if (!attn_tp) throw std::logic_error("residual slicing requires the attention TP group");
    const auto size = attn_tp->world_size(), rank = attn_tp->rank();
    const auto rows = residual.size(0), count = rows / size, extra = rows % size;
    return residual.narrow(0, rank * count + std::min<std::int64_t>(rank, extra), count + (rank < extra));
  };
  value->gather_residual_attn_tp = [attn_tp](at::Tensor residual) {
    if (!attn_tp) throw std::logic_error("residual gathering requires the attention TP group");
    auto shape = residual.sizes().vec();
    shape[0] *= attn_tp->world_size();
    auto gathered = at::empty(shape, residual.options());
    attn_tp->all_gather_into_tensor(gathered, residual);
    return gathered;
  };
  return value;
}
Update bind_update(Update update, ForwardBatch& batch, const std::any& context) {
  if (!update) throw std::invalid_argument("residual update is missing");
  if (!update->bind) return update;
  auto bound = update->bind(batch, context);
  if (!bound || bound->is_plain_add != update->is_plain_add ||
      bound->applied_at_exit != update->applied_at_exit ||
      bound->outlives_layer != update->outlives_layer ||
      bound->writes_stream != update->writes_stream ||
      bound->quantized_sum != update->quantized_sum)
    throw std::invalid_argument("invocation update changed a declared capability");
  if (bound->bind) throw std::invalid_argument("invocation update must have bind = None");
  return bound;
}
at::Tensor DeclaredSum::complete(at::Tensor value) const {
  return complete_sum ? complete_sum(std::move(value)) : sum(group, std::move(value));
}
bool Contribution::has_owed() const { return !std::holds_alternative<std::monostate>(owed); }
ProducerOutput Contribution::for_boundary() const {
  if (const auto* output = std::get_if<UnreducedOutput>(&owed)) return *output;
  if (const auto* output = std::get_if<std::shared_ptr<DeferredFinalize>>(&owed)) return *output;
  return value;
}
at::Tensor Contribution::complete() {
  at::Tensor completed;
  if (const auto* declared = std::get_if<DeclaredSum>(&owed)) completed = declared->complete(value);
  else if (has_owed()) completed = complete_owed(for_boundary());
  else return value;
  // A failed completion leaves owed intact; a successful one happens once.
  value = std::move(completed);
  owed = std::monostate{};
  return value;
}
void Contribution::release() {
  value = at::Tensor{};
  owed = std::monostate{};
  update.reset();
}

ResidualStream::ResidualStream(at::Tensor value) : residual(std::move(value)) {}
std::pair<LayerOutput, std::shared_ptr<ResidualStream>> ResidualStream::from_handoff(
    at::Tensor hidden, at::Tensor residual, Update update) {
  auto stream = std::make_shared<ResidualStream>(residual);
  LayerOutput output = residual.defined() ? stream->record(hidden, std::move(update)) : stream->write(hidden);
  return {output, std::move(stream)};
}
at::Tensor ResidualStream::write(at::Tensor value) {
  if (pending) pending->release();
  residual = std::move(value);
  pending.reset();
  return residual;
}
LayerOutput ResidualStream::record(ProducerOutput output, Update update, std::optional<DeclaredSum> declared) {
  if (pending) throw std::logic_error("cannot replace an unconsumed producer contribution");
  auto contribution = std::make_shared<Contribution>();
  contribution->update = std::move(update);
  if (declared) {
    if (!std::holds_alternative<at::Tensor>(output))
      throw std::logic_error("a declared sum cannot carry another completion");
    contribution->value = std::get<at::Tensor>(output);
    contribution->owed = std::move(*declared);
  } else if (auto* partial = std::get_if<UnreducedOutput>(&output)) {
    contribution->value = partial->partial;
    contribution->owed = std::move(*partial);
  } else if (auto* finalize = std::get_if<std::shared_ptr<DeferredFinalize>>(&output)) {
    contribution->owed = std::move(*finalize);
  } else contribution->value = std::get<at::Tensor>(output);
  if (!contribution->update || contribution->update->bind)
    throw std::logic_error("bind an invocation update at the stage before recording it");
  pending = std::move(contribution);
  if (pending->has_owed()) return OwedOutput{pending};
  return pending->value;
}
void ResidualStream::check(const LayerOutput& hidden) const {
  const auto* handle = std::get_if<OwedOutput>(&hidden);
  const auto* tensor = std::get_if<at::Tensor>(&hidden);
  if (!pending) {
    if (handle) throw std::logic_error("an owed handle has no contribution in this stream");
    if (residual.defined() && !tensor->is_same(residual))
      throw std::logic_error("written residual does not match the supplied output");
    return;
  }
  const bool valid = pending->has_owed() ? handle && handle->contribution == pending
                                        : tensor && tensor->is_same(pending->value);
  if (!valid) throw std::logic_error("output does not belong to this residual stream; change layer outputs through boundary accessors");
}
std::pair<ProducerOutput, at::Tensor> ResidualStream::input(const LayerOutput& hidden) const {
  check(hidden);
  if (pending) return {pending->for_boundary(), residual};
  return {std::get<at::Tensor>(hidden), at::Tensor{}};
}
at::Tensor ResidualStream::complete(const LayerOutput& hidden) {
  check(hidden);
  return pending ? pending->complete() : std::get<at::Tensor>(hidden);
}
at::Tensor ResidualStream::snapshot(const LayerOutput& hidden) const {
  check(hidden);
  if (!pending) return std::get<at::Tensor>(hidden).clone();
  if (!pending->update->is_plain_add) throw std::logic_error("snapshot requires a plain residual update");
  at::Tensor value;
  if (!pending->has_owed()) value = pending->value;
  else if (const auto* declared = std::get_if<DeclaredSum>(&pending->owed))
    value = declared->complete(pending->value.clone());
  else if (const auto* partial = std::get_if<UnreducedOutput>(&pending->owed)) {
    auto copy = *partial;
    copy.partial = partial->partial.clone();
    value = copy.complete();
  } else throw std::logic_error("a finalize handoff requires main-output capture");
  return residual.defined() ? value + residual : value.clone();
}
std::pair<ProducerOutput, at::Tensor> ResidualStream::export_output(const LayerOutput& hidden, bool takes_handoff) {
  check(hidden);
  if (!pending) return {std::get<at::Tensor>(hidden), at::Tensor{}};
  if (takes_handoff) {
    if (const auto* finalize = std::get_if<std::shared_ptr<DeferredFinalize>>(&pending->owed))
      return {*finalize, residual};
  }
  return {pending->complete(), residual};
}
void ResidualStream::clear() {
  if (transport) transport->invocation->release();
  if (pending) pending->release();
  pending.reset();
  residual = at::Tensor{};
  transport.reset();
}
at::Tensor buffer(const LayerOutput& output) {
  if (const auto* handle = std::get_if<OwedOutput>(&output)) return handle->contribution->value;
  return std::get<at::Tensor>(output);
}

namespace residual_batch {
void start(ForwardBatch& batch) { batch.residual_stream = std::make_shared<ResidualStream>(); }
ResidualStream& stream_of(ForwardBatch& batch) {
  if (!batch.residual_stream) throw std::logic_error("start the layer stack before entering a stage");
  return *batch.residual_stream;
}
void clear(ForwardBatch& batch) {
  if (batch.residual_stream) batch.residual_stream->clear();
  batch.residual_stream.reset();
}
at::Tensor set_written(at::Tensor value, ForwardBatch& batch) {
  batch.residual_stream = std::make_shared<ResidualStream>(value);
  return value;
}
at::Tensor written_residual(ForwardBatch& batch) { return stream_of(batch).residual; }
at::Tensor complete_output(const LayerOutput& hidden, ForwardBatch& batch) { return stream_of(batch).complete(hidden); }
LayerOutput take_output(const LayerOutput& hidden, ForwardBatch& batch) {
  auto& stream = stream_of(batch);
  stream.check(hidden);
  if (stream.pending) throw std::logic_error("write the residual update before taking the final output");
  batch.residual_stream.reset();
  return hidden;
}
at::Tensor snapshot(const LayerOutput& hidden, ForwardBatch& batch) { return stream_of(batch).snapshot(hidden); }
at::Tensor add_to_output(const LayerOutput& hidden, ForwardBatch& batch, const at::Tensor& extra) {
  auto value = stream_of(batch).complete(hidden);
  value.add_(extra);
  return value;
}
at::Tensor fold(const LayerOutput& hidden, ForwardBatch& batch) {
  auto& stream = stream_of(batch);
  if (stream.pending && !stream.pending->update->is_plain_add)
    throw std::logic_error("fold requires a plain residual update");
  auto [output, residual] = stream.export_output(hidden);
  auto value = complete_owed(output);
  if (residual.defined()) value = value + residual;
  return stream.write(value);
}
ReplayHandoff export_replay_handoff(const LayerOutput& hidden, ForwardBatch& batch) {
  auto& stream = stream_of(batch);
  stream.check(hidden);
  if (stream.pending && stream.pending->has_owed())
    throw std::logic_error("complete the contribution before a graph replay handoff");
  auto [value, residual] = stream.input(hidden);
  const auto update = stream.pending ? stream.pending->update : plain_add();
  ReplayHandoff result{std::get<at::Tensor>(value), residual,
      update->replay_update ? update->replay_update : update,
      !stream.pending && stream.residual.defined()};
  clear(batch);
  return result;
}
LayerOutput import_replay_handoff(const ReplayHandoff& handoff, ForwardBatch& batch, const std::any& context) {
  if (handoff.written) {
    if (handoff.residual.defined()) throw std::invalid_argument("a written replay handoff has no separate residual");
    return set_written(handoff.value, batch);
  }
  if (!handoff.residual.defined()) {
    start(batch);
    return handoff.value;
  }
  auto [hidden, stream] = ResidualStream::from_handoff(
      handoff.value, handoff.residual, bind_update(handoff.update, batch, context));
  batch.residual_stream = std::move(stream);
  return hidden;
}
at::Tensor final_norm(const LayerOutput& hidden, ForwardBatch& batch, const FinalNorm& norm,
    const Capture& capture, const FinalizeNorm& finalize_norm, bool skip_empty) {
  auto& stream = stream_of(batch);
  stream.check(hidden);
  if (stream.pending && !stream.pending->update->is_plain_add)
    throw std::logic_error("output/residual pair requires a plain residual update; apply the producer update before export");
  auto [output, residual] = stream.export_output(hidden, bool(finalize_norm));
  clear(batch);
  if (const auto* finalize = std::get_if<std::shared_ptr<DeferredFinalize>>(&output)) {
    if (!residual.defined()) throw std::logic_error("invalid final deferred MoE handoff");
    auto [value, written] = finalize_norm(*finalize, residual);
    if (capture) capture(written);
    return value;
  }
  auto value = std::get<at::Tensor>(output);
  if (skip_empty && value.size(0) == 0) {
    if (capture) capture(value);
    return value;
  }
  if (!residual.defined() && capture) capture(value);
  auto [normalized, written] = norm(value, residual);
  if (residual.defined() && capture) capture(written);
  return normalized;
}
}  // namespace residual_batch
}  // namespace qvac_grid::layer_boundary
