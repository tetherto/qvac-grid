#include "qvac_grid/layers/layer_boundary/row_transport.h"
#include "qvac_grid/model_executor/forward_batch.h"

namespace qvac_grid::layer_boundary {
void validate_invocation(const ComputeTransport& invocation,
    const TransportRows& ordinary, const std::optional<TransportRows>& overlapped) {
  const auto* expected = invocation.is_overlapped
      ? (overlapped ? &*overlapped : nullptr) : &ordinary;
  if (!expected || invocation.rows != *expected)
    throw std::invalid_argument("compute transport does not match its declared rows and sum");
  if (invocation.defers_sum && (invocation.sum_in_return || expected->compute != expected->returned))
    throw std::invalid_argument("a deferred transport sum must already be on its return rows");
  if (invocation.sum_in_return && !expected->group)
    throw std::invalid_argument("a transport move cannot complete an undeclared sum");
}

at::Tensor bind_transport(const void* stage, const RowTransport& transport,
    BatchVariant variant, at::Tensor input, ForwardBatch& batch, const std::any& context) {
  auto& stream = residual_batch::stream_of(batch);
  if (stream.transport)
    throw std::logic_error("cannot replace an unconsumed compute transport");
  const auto& ordinary = transport.rows.at(variant);
  std::optional<TransportRows> overlapped;
  if (transport.overlapped_rows) {
    auto it = transport.overlapped_rows->find(variant);
    if (it != transport.overlapped_rows->end()) overlapped = it->second;
  }
  auto invocation = transport.bind(input, batch, context, ordinary, overlapped);
  if (!invocation) throw std::invalid_argument("row transport must bind a ComputeTransport invocation");
  validate_invocation(*invocation, ordinary, overlapped);
  stream.transport = std::make_shared<ComputeTransportBinding>(ComputeTransportBinding{stage, invocation});
  return invocation->input;
}

std::shared_ptr<ComputeTransport> transport_context(const void* stage, ForwardBatch& batch) {
  const auto& binding = residual_batch::stream_of(batch).transport;
  if (!binding || binding->stage != stage)
    throw std::logic_error("no prepared compute transport for this stage");
  return binding->invocation;
}

TransportExit::TransportExit(const void* stage, ForwardBatch& batch, Update update,
    bool writes, GroupResolver resolve, const std::any& context)
    : stream_(batch.residual_stream), writes_residual_(writes), resolve_(std::move(resolve)) {
  invocation_ = transport_context(stage, batch);
  update_ = bind_update(std::move(update), batch, context);
}

void TransportExit::run(const std::function<void(TransportExit&)>& body) {
  try { invocation_->enter_scope(); }
  catch (...) { stream_->transport.reset(); throw; }
  std::exception_ptr failure;
  try { body(*this); } catch (...) { failure = std::current_exception(); }
  std::exception_ptr exit_failure;
  try { invocation_->exit_scope(failure); } catch (...) { exit_failure = std::current_exception(); }
  // Like Python's finally: release precedes clearing, even if the scope exit
  // threw. A throwing release retains the binding.
  invocation_->release();
  stream_->transport.reset();
  if (exit_failure) std::rethrow_exception(exit_failure);
  if (failure) std::rethrow_exception(failure);
  if (!used_) throw std::logic_error("compute transport exited without finish");
}

LayerOutput TransportExit::finish(ProducerOutput output) {
  if (used_) throw std::logic_error("compute transport was already consumed");
  used_ = true;
  output = invocation_->prepare_output(std::move(output));
  const auto& rows = invocation_->rows;
  if (const auto* partial = std::get_if<UnreducedOutput>(&output)) {
    if (partial->complete_sum || partial->reduce_to_dp_local)
      throw std::invalid_argument("operand transport requires its declared sum group");
    const bool known = (rows.group && resolve_(*rows.group) == partial->group) ||
        (rows.decode_group && resolve_(*rows.decode_group) == partial->group);
    if (!known) throw std::invalid_argument("transport output owes an undeclared sum group");
  } else if (const auto* finalize = std::get_if<std::shared_ptr<DeferredFinalize>>(&output)) {
    const auto group = (*finalize)->completion_group();
    if (rows.group != group && rows.decode_group != group)
      throw std::invalid_argument("transport finalize owes an undeclared sum group");
  }
  if (!invocation_->defers_sum || writes_residual_) output = complete_owed(output);
  output = invocation_->return_output(std::move(output));
  if (writes_residual_)
    return stream_->write(update_->update(std::get<at::Tensor>(output), stream_->residual));
  return stream_->record(std::move(output), update_);
}
}  // namespace qvac_grid::layer_boundary
