#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

namespace qvac_grid {

std::vector<int> collective_group_devices(NcclGroup& group) {
  std::vector<int> devices = group.devices();
  if (!group.process_rank_mode()) return devices;
  const int local = devices.front();
  const auto* bytes = reinterpret_cast<const std::uint8_t*>(&local);
  const auto gathered =
      group.all_gather_bytes(std::vector<std::uint8_t>(bytes, bytes + sizeof(int)));
  devices.clear();
  for (const auto& rank : gathered) {
    int device = 0;
    std::memcpy(&device, rank.data(), sizeof(int));
    devices.push_back(device);
  }
  return devices;
}

void dispatch_custom_allreduce(NcclGroup& group, const AotKernelPackage& package,
                               const PackageKernels& kernels, const std::vector<int>& devices,
                               bool disable_custom_all_reduce, std::string_view log_prefix) {
  if (group.single_rank_mode() || disable_custom_all_reduce) return;
  const auto world = group.world_size();
  const bool peer_access = cuda_peer_access_available(devices);
  // CustomAllReduceV2 when can_use_custom_all_reduce_v2 admits the group,
  // else the legacy CustomAllreduce when can_use_custom_all_reduce_with_nvlink
  // does, else none.
  const bool full_nvlink = is_full_nvlink(devices);
  const bool has_table = std::any_of(
      package.manifest().data_files().begin(), package.manifest().data_files().end(),
      [](const auto& file) { return file.name == "custom_all_reduce_v2"; });
  std::map<std::int64_t, CustomAllReduceV2Config> configs;
  if (has_table) {
    int sm_count = 0;
    const auto status =
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, group.devices().front());
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    configs = custom_all_reduce_v2_configs(kernels.data("custom_all_reduce_v2"), sm_count);
  }
  const bool v2_world = configs.contains(world);
  // CustomAllreduce._SUPPORTED_WORLD_SIZES.
  const bool legacy_world = world == 2 || world == 4 || world == 6 || world == 8;
  if ((v2_world || !has_table) && full_nvlink && peer_access) {
    const std::string module = "custom_all_reduce_bf16_t_" + std::to_string(world) + "_true";
    if (!has_table || !kernels.has_module("communicator") || !kernels.has_module(module))
      throw std::runtime_error(
          "this NVLink topology reduces with CustomAllReduceV2, but the package lacks its "
          "custom_all_reduce_v2 table or the communicator/" + module + " modules; rebuild the "
          "package, or pass --disable-custom-all-reduce to reduce with NCCL");
    const CustomAllReduceV2Kernels car_kernels{
        reinterpret_cast<void*>(kernels.tvm_function("communicator", "register_communicator")),
        reinterpret_cast<void*>(kernels.tvm_function(module, "all_reduce"))};
    {
      // The group owns the custom all-reduce, which reaches it for its handle
      // exchanges (a raw pointer: the group outlives it). Its workspace is the
      // group's symmetric memory.
      NcclGroup* owner = &group;
      group.set_custom_all_reduce(std::make_unique<CustomAllReduceV2>(
          CustomAllReduceV2ProcessRank{
              group.devices().front(), group.rank(), world,
              [owner](const std::vector<std::uint8_t>& bytes) {
                return owner->all_gather_bytes(bytes);
              },
              group.symmetric_memory(),
              group.symmetric_workspaces()},
          configs.at(world), car_kernels));
    }
    std::cerr << log_prefix << ": custom_all_reduce_v2 ranks=" << world << '\n';
    return;
  }
  if (legacy_world && (world == 2 || full_nvlink) && peer_access)
    throw std::runtime_error(
        "this topology (TP" + std::to_string(world) +
        (full_nvlink ? "" : " without full NVLink") +
        ") needs the legacy CustomAllreduce, which the native runtime does not implement; "
        "pass --disable-custom-all-reduce to "
        "reduce with NCCL");
  std::cerr << log_prefix << ": no custom all-reduce for this topology; NCCL\n";
}

}  // namespace qvac_grid
