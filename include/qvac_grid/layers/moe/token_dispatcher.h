#pragma once
#include "qvac_grid/layers/moe/moe_runner.h"
#include <stdexcept>
#include <utility>

namespace qvac_grid {
// Standard token-dispatch boundary. The model supplies its rank-local mapping
// at startup; dispatch preserves global IDs for FlashInfer CUTLASS.
class StandardDispatcher {
public:
  // int32 [num_experts], global id -> local id, or -1 for an expert another EP
  // rank owns. Undefined: no expert parallelism.
  void set_local_expert_mapping(at::Tensor mapping) {
    local_expert_mapping_ = std::move(mapping);
    // One trailing -1 entry: ATen indexing wraps the -1 drop sentinel to it, so
    // a single gather computes where(ids < 0, -1, mapping[ids.clamp_min(0)]).
    sentinel_table_ = local_expert_mapping_.defined()
        ? at::cat({local_expert_mapping_, at::full({1}, -1, local_expert_mapping_.options())})
        : at::Tensor();
  }
  [[nodiscard]] const at::Tensor& local_expert_mapping() const noexcept {
    return local_expert_mapping_;
  }
  // method_maps: the method gathers the local IDs from the returned table
  // in its own first launch, so the IDs stay global here.
  StandardDispatchOutput dispatch(const at::Tensor &hidden_states,
                                  const TopKOutput &topk_output, bool method_maps = false) const {
    // Bypassed routing reaches a fused router that selects over every expert
    // and runs the rank's block through its local expert offset; the mapping
    // applies to the standard format only.
    if (const auto* bypassed = std::get_if<BypassedTopKOutput>(&topk_output))
      return {hidden_states, *bypassed, {}, {}};
    const auto& standard = std::get<StandardTopKOutput>(topk_output);
    auto local = standard;
    if (local_expert_mapping_.defined() && local_expert_mapping_.device() != hidden_states.device())
      throw std::invalid_argument("StandardDispatcher: expert mapping device mismatch");
    if (local_expert_mapping_.defined() && method_maps)
      return {hidden_states, standard, standard.topk_ids, sentinel_table_};
    if (local_expert_mapping_.defined())
      local.topk_ids = sentinel_table_.index({standard.topk_ids});
    return {hidden_states, local, standard.topk_ids, {}};
  }
  at::Tensor combine(const StandardCombineInput &input) const {
    return input.hidden_states;
  }

private:
  at::Tensor local_expert_mapping_;
  at::Tensor sentinel_table_;
};
} // namespace qvac_grid
