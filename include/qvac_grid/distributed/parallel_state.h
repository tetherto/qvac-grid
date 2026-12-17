#pragma once

#include <memory>

namespace qvac_grid {
class NcclGroup;
class ParallelTopology;

// Collective over TP at startup. Each rank receives its own attention-TP
// subgroup of contiguous TP ranks, in TP-rank order. DP=1 aliases TP without
// allocating or communicating; singleton attention groups own no NCCL
// communicator. The returned shared_ptr owns only the subgroup, never the
// parent TP group.
std::shared_ptr<NcclGroup> create_attention_tp_group(
    const std::shared_ptr<NcclGroup>& tp, const ParallelTopology& topology);

// The process-wide TP group. ModelRunner owns its lifetime; layers borrow it
// for their tensor-parallel all-reduce and all-gather.
void initialize_model_parallel(const std::shared_ptr<NcclGroup>& group);
std::shared_ptr<NcclGroup> get_tp_group();
}  // namespace qvac_grid
