#pragma once

#include "qvac_grid/layers/layer_boundary/residual.h"
#include "qvac_grid/layers/layer_boundary/contracts.h"
#include <exception>
#include <map>

namespace qvac_grid::layer_boundary {
struct TransportRows {
  Layout source, compute, returned;
  std::optional<SumGroup> group, decode_group;
  bool operator==(const TransportRows&) const = default;
};

// Invocation state belongs to the forward, not the stage. Scope callbacks
// retain backend context; errors propagate through C++ exceptions.
class ComputeTransport {
 public:
  virtual ~ComputeTransport() = default;
  at::Tensor input;
  TransportRows rows;
  bool is_overlapped = false, defers_sum = false, sum_in_return = false;
  virtual void enter_scope() {}
  virtual void exit_scope(std::exception_ptr) {}
  virtual void release() {}
  virtual ProducerOutput prepare_output(ProducerOutput output) { return output; }
  virtual ProducerOutput return_output(ProducerOutput output) { return output; }
};

struct RowTransport {
  using Rows = std::map<BatchVariant, TransportRows>;
  Rows rows;
  using Binder = std::function<std::shared_ptr<ComputeTransport>(
      at::Tensor, ForwardBatch&, const std::any&, const TransportRows&,
      const std::optional<TransportRows>&)>;
  Binder bind;
  std::optional<Rows> overlapped_rows;
  RowTransport facts() const { return {rows, {}, overlapped_rows}; }
};

void validate_invocation(const ComputeTransport&, const TransportRows&,
                         const std::optional<TransportRows>& = {});

struct ComputeTransportBinding {
  // Borrowed identity of the owning StageBoundary, never dereferenced here.
  const void* stage;
  std::shared_ptr<ComputeTransport> invocation;
};
// The transport part of StageBoundary::prepare_input, after it writes the
// residual.
at::Tensor bind_transport(const void* stage, const RowTransport&, BatchVariant,
                          at::Tensor, ForwardBatch&, const std::any& context = {});
std::shared_ptr<ComputeTransport> transport_context(const void* stage, ForwardBatch&);

class TransportExit {
 public:
  using GroupResolver = std::function<std::shared_ptr<NcclGroup>(SumGroup)>;
  // Borrow the selected StagePath's update/write policy. The resolver borrows
  // worker groups instead of process-global state.
  TransportExit(const void* stage, ForwardBatch&, Update, bool writes_residual,
                GroupResolver, const std::any& update_context = {});
  TransportExit(const TransportExit&) = delete;
  TransportExit& operator=(const TransportExit&) = delete;
  // C++ equivalent of `with exit: ...`: finish once inside body, including
  // empty compute. All scope exits release and clear the forward's binding.
  void run(const std::function<void(TransportExit&)>& body);
  LayerOutput finish(ProducerOutput);

 private:
  std::shared_ptr<ResidualStream> stream_;
  std::shared_ptr<ComputeTransport> invocation_;
  Update update_;
  bool writes_residual_, used_ = false;
  GroupResolver resolve_;
};
}  // namespace qvac_grid::layer_boundary
