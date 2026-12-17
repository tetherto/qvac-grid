#pragma once

#include "qvac_grid/layers/layer_boundary/layout.h"
#include <ATen/ATen.h>
#include <functional>
#include <memory>
#include <variant>

namespace qvac_grid { class NcclGroup; }
namespace qvac_grid::layer_boundary {
using TensorTransform = std::function<at::Tensor(at::Tensor)>;

// A resolved worker communicator replaces a process-global group lookup. An
// owed output never performs the residual update itself.
struct UnreducedOutput {
  at::Tensor partial;
  std::shared_ptr<NcclGroup> group;
  TensorTransform reduce_to_dp_local;
  TensorTransform complete_sum;

  UnreducedOutput(at::Tensor, std::shared_ptr<NcclGroup> = {},
                  TensorTransform reduce_to_dp_local = {}, TensorTransform complete_sum = {});
  at::Tensor complete() const;
};

struct DeferredFinalize {
  virtual ~DeferredFinalize() = default;
  virtual SumGroup completion_group() const { return SumGroup::MOE_OUTPUT; }
  virtual at::Tensor complete() = 0;
};

using ProducerOutput = std::variant<at::Tensor, UnreducedOutput, std::shared_ptr<DeferredFinalize>>;
at::Tensor complete_owed(const ProducerOutput&);
}  // namespace qvac_grid::layer_boundary
