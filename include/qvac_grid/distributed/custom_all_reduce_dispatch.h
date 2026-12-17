#pragma once

// The choice of a tensor-parallel group's custom all-reduce, shared by every
// model: the package supplies the kernels and the dispatch table, the group
// and the hardware the rest.

#include <string_view>
#include <vector>

namespace qvac_grid {

class AotKernelPackage;
class NcclGroup;
class PackageKernels;

// Every rank's CUDA device, in rank order, for the topology checks:
// the group's own devices when one process drives every rank; gathered from
// the peers (they share the visible device set) for a process-rank worker,
// which makes the call collective there.
[[nodiscard]] std::vector<int> collective_group_devices(NcclGroup& group);

// Gives `group` its custom all-reduce communicator. Nothing for a group of one
// rank or of one shared device, or with --disable-custom-all-reduce.
// Otherwise: CustomAllReduceV2 when its world size is in the package's
// custom_all_reduce_v2 table (or the package has no table), every device pair
// has NVLink (is_full_nvlink) and peer access; the legacy CustomAllreduce,
// which is not implemented, is refused with a message naming
// --disable-custom-all-reduce; else none, and the group reduces with NCCL.
// A package without the table, the communicator module or the world size's
// custom_all_reduce_bf16_t_<world>_true module where CustomAllReduceV2 would
// run is refused as well. `devices` is collective_group_devices(group); every
// rank calls this at the same point (the CustomAllReduceV2 constructor is
// collective). `log_prefix` names the caller in the log lines.
void dispatch_custom_allreduce(NcclGroup& group, const AotKernelPackage& package,
                               const PackageKernels& kernels, const std::vector<int>& devices,
                               bool disable_custom_all_reduce, std::string_view log_prefix);

}  // namespace qvac_grid
