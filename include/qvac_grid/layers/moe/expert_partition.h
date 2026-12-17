#pragma once

#include "qvac_grid/distributed/parallel_topology.h"
#include <ATen/ATen.h>

namespace qvac_grid {

// Standard dispatch places contiguous routed experts on each expert rank.
// Each expert's intermediate dimension is sharded over its MoE TP group.
struct ExpertPartition {
  ExpertPartition(std::int64_t experts, const ParallelTopology& topology, std::int64_t rank)
      : total(experts), tp_rank(topology.moe_tp_rank(rank)), tp_size(topology.moe_tp_size()) {
    if (experts <= 0 || experts % topology.moe_ep_size())
      throw std::invalid_argument("the routed expert count must be divisible by --ep-size");
    count = experts / topology.moe_ep_size();
    first = count * topology.moe_ep_rank(rank);
  }

  at::Tensor mapping(const at::Device& device) const {
    if (count == total) return {};
    auto options = at::TensorOptions().device(device).dtype(at::kInt);
    auto ids = at::full({total}, -1, options);
    ids.narrow(0, first, count).copy_(at::arange(count, options));
    return ids;
  }

  std::int64_t total, tp_rank, tp_size, first, count;
};

}  // namespace qvac_grid
