#include "qvac_grid/distributed/parallel_state.h"
#include "qvac_grid/distributed/parallel_topology.h"
#include "qvac_grid/distributed/nccl_group.h"

#include <cstring>
#include <mutex>
#include <stdexcept>

namespace qvac_grid {
namespace {
std::mutex group_mutex;
std::weak_ptr<NcclGroup> tp_group;
}
std::shared_ptr<NcclGroup> create_attention_tp_group(
    const std::shared_ptr<NcclGroup>& tp, const ParallelTopology& topology) {
  if (!tp || tp->world_size() != topology.tp_size())
    throw std::invalid_argument("attention topology must match the parent TP group");
  if (topology.attn_dp_size() == 1) return tp;
  ncclUniqueId id{};
  const auto rank = topology.attn_tp_rank(tp->rank());
  const auto size = topology.attn_tp_size();
  if (size > 1) {
    if (rank == 0) {
      const auto status = ncclGetUniqueId(&id);
      if (status != ncclSuccess)
        throw std::runtime_error(std::string("ncclGetUniqueId(attention TP): ") +
                                 ncclGetErrorString(status));
    }
    std::vector<std::uint8_t> local(sizeof(id));
    std::memcpy(local.data(), &id, sizeof(id));
    const auto ids = tp->all_gather_bytes(local);
    const auto leader = topology.scheduler_leader(topology.attn_dp_rank(tp->rank()));
    std::memcpy(&id, ids.at(leader).data(), sizeof(id));
  }
  // The attention group connects at first use (after the pools are sized);
  // until then its startup handle exchanges ride the parent TP group.
  auto group = NcclGroup::create_process_group(tp->devices().front(), rank, size, id,
                                               NcclGroup::Connect::kFirstUse);
  if (size > 1) group->gather_bytes_through_parent(tp, topology.attn_tp_ranks(tp->rank()));
  return group;
}

void initialize_model_parallel(const std::shared_ptr<NcclGroup>& group) {
  if (!group) throw std::invalid_argument("initialize_model_parallel requires a TP group");
  const std::lock_guard lock(group_mutex);
  if (auto active = tp_group.lock(); active && active != group)
    throw std::logic_error("the process already has a different TP group");
  tp_group = group;
}
std::shared_ptr<NcclGroup> get_tp_group() {
  const std::lock_guard lock(group_mutex);
  auto group = tp_group.lock();
  if (!group) throw std::logic_error("tensor parallel collectives require ModelRunner.init_collectives");
  return group;
}
}  // namespace qvac_grid
