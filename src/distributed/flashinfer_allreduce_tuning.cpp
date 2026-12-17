#include "qvac_grid/distributed/flashinfer_allreduce_tuning.h"

#include "qvac_grid/distributed/custom_all_reduce_dispatch.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>

namespace qvac_grid {

bool flashinfer_use_oneshot(std::int64_t token_num, std::int64_t hidden_dim,
                            std::int64_t world_size, std::optional<double> oneshot_max_comm_mib) {
  double limit_mb = 0.0;
  switch (world_size) {
    case 2: limit_mb = 512; break;
    case 4: limit_mb = 64; break;
    case 8: limit_mb = 42; break;
    default:
      throw std::runtime_error(
          "FlashInfer's all-reduce fusion one-shot heuristic has no entry for world size " +
          std::to_string(world_size));
  }
  if (oneshot_max_comm_mib) limit_mb = *oneshot_max_comm_mib;
  constexpr std::int64_t kElementSize = 2;  // bf16
  const double comm_size_mb = static_cast<double>(token_num * hidden_dim * 2 * world_size *
                                                  kElementSize) /
                              1024.0 / 1024.0;
  bool use_oneshot = comm_size_mb <= limit_mb;
  constexpr std::int64_t kMaxCommSize = 2147483647LL & ~((std::int64_t{1} << 21) - 1);
  if (token_num * hidden_dim * 2 * world_size > kMaxCommSize && use_oneshot)
    use_oneshot = false;
  if (!use_oneshot && token_num <= world_size) {
    if (oneshot_max_comm_mib && token_num * hidden_dim * 2 * world_size <= kMaxCommSize)
      return true;
    throw std::runtime_error(
        "FlashInfer two-shot all-reduce fusion needs more tokens than ranks");
  }
  return use_oneshot;
}

namespace {

void check_format(const json::Value& table) {
  if (table.at("format_version").integer() != 1)
    throw std::runtime_error("flashinfer_allreduce: unsupported format_version");
}

// The entry of `list` for `world_size` whose device_name is every rank's
// device, after checking that no device and world size appear twice.
const json::Value* matching_entry(const json::Value& list, std::string_view key,
                                  const std::vector<std::string>& device_names,
                                  std::int64_t world_size) {
  const json::Value* found = nullptr;
  std::set<std::pair<std::string, std::int64_t>> seen;
  for (const auto& entry : list.array()) {
    const std::string& device = entry.at("device_name").string();
    const std::int64_t world = entry.at("world_size").integer();
    if (device.empty() || world < 2)
      throw std::runtime_error("flashinfer_allreduce: each " + std::string(key) +
                               " entry needs a device_name and a world_size of at least 2");
    if (!seen.emplace(device, world).second)
      throw std::runtime_error("flashinfer_allreduce: two " + std::string(key) + " entries for " +
                               device + " at world size " + std::to_string(world));
    if (world == world_size && !device_names.empty() &&
        std::all_of(device_names.begin(), device_names.end(),
                    [&](const std::string& name) { return name == device; }))
      found = &entry;
  }
  return found;
}

}  // namespace

std::optional<double> flashinfer_allreduce_oneshot_max_comm_mib(
    const json::Value& table, const std::vector<std::string>& device_names,
    std::int64_t world_size) {
  check_format(table);
  const auto& list = table.at("all_reduce_oneshot_max_comm_mib");
  for (const auto& entry : list.array()) {
    const double limit = entry.at("max_comm_mib").number();
    if (!std::isfinite(limit) || limit <= 0)
      throw std::runtime_error("flashinfer_allreduce: each entry needs a positive max_comm_mib");
  }
  const json::Value* entry =
      matching_entry(list, "all_reduce_oneshot_max_comm_mib", device_names, world_size);
  if (entry == nullptr) return std::nullopt;
  return entry->at("max_comm_mib").number();
}

std::optional<AllReduceByteRange> flashinfer_allreduce_custom_first_bytes(
    const json::Value& table, const std::vector<std::string>& device_names,
    std::int64_t world_size) {
  check_format(table);
  if (!table.object().contains("custom_all_reduce_first")) return std::nullopt;
  const auto& list = table.at("custom_all_reduce_first");
  for (const auto& entry : list.array()) {
    const std::int64_t min_bytes = entry.at("min_bytes").integer();
    const std::int64_t max_bytes = entry.at("max_bytes").integer();
    if (min_bytes < 1 || max_bytes < min_bytes)
      throw std::runtime_error(
          "flashinfer_allreduce: each custom_all_reduce_first entry needs 1 <= min_bytes <= "
          "max_bytes");
  }
  const json::Value* entry =
      matching_entry(list, "custom_all_reduce_first", device_names, world_size);
  if (entry == nullptr) return std::nullopt;
  return AllReduceByteRange{entry->at("min_bytes").integer(), entry->at("max_bytes").integer()};
}

void apply_flashinfer_allreduce_tuning(NcclGroup& group, const PackageKernels& kernels,
                                       std::string_view log_prefix) {
  if (group.single_rank_mode() || !group.flashinfer_allreduce_enabled()) return;
  const auto& files = kernels.manifest().data_files();
  if (std::none_of(files.begin(), files.end(),
                   [](const auto& file) { return file.name == "flashinfer_allreduce"; }))
    return;
  std::vector<std::string> names;
  for (const int device : collective_group_devices(group)) {
    cudaDeviceProp properties{};
    const auto status = cudaGetDeviceProperties(&properties, device);
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    names.emplace_back(properties.name);
  }
  const json::Value& table = kernels.data("flashinfer_allreduce");
  if (const auto limit =
          flashinfer_allreduce_oneshot_max_comm_mib(table, names, group.world_size())) {
    group.set_flashinfer_allreduce_oneshot_max_comm_mib(*limit);
    if (group.rank() == 0)
      std::cerr << log_prefix << ": FlashInfer all-reduce one-shot up to " << *limit
                << " MiB communication size (" << names.front() << ", " << group.world_size()
                << " ranks)\n";
  }
  // Kept even before the group's custom all-reduce exists (ModelRunner
  // dispatches it later); without one the range has no effect.
  if (const auto range =
          flashinfer_allreduce_custom_first_bytes(table, names, group.world_size())) {
    group.set_custom_all_reduce_first_bytes(range->min_bytes, range->max_bytes);
    if (group.rank() == 0)
      std::cerr << log_prefix << ": custom all-reduce, where it takes the size, precedes "
                << "FlashInfer's for " << range->min_bytes << ".." << range->max_bytes
                << " bytes (" << names.front() << ", " << group.world_size() << " ranks)\n";
  }
}

}  // namespace qvac_grid
