#pragma once

#include "qvac_grid/mem_cache/host_memory_budget.h"
#include <filesystem>
#include <optional>

namespace qvac_grid {

// Host memory discovery. Paths are internal discovery inputs, allowing
// namespace-aware callers and tests to supply a procfs/sysfs mount.
std::optional<std::int64_t> cgroup_memory_headroom_bytes(
    const std::filesystem::path& proc_root = "/proc");
std::optional<std::int64_t> cgroup_hugetlb_headroom_bytes(
    std::int64_t page_size, const std::filesystem::path& proc_root = "/proc");
std::int64_t available_host_memory_bytes(
    bool allow_cgroup_fallback = false,
    const std::filesystem::path& proc_root = "/proc");
std::int64_t hugetlb_pool_free_bytes(
    HostPagePolicy policy, const std::filesystem::path& proc_root = "/proc",
    const std::filesystem::path& hugepage_root = "/sys/kernel/mm/hugepages");

// Launch placement is supplied by the existing parallel context (world/nnodes),
// not inferred from CUDA visibility. The sampler itself owns no reservation.
HostMemorySampler make_host_memory_sampler(
    std::int64_t ranks_per_host, HostPagePolicy policy,
    std::filesystem::path proc_root = "/proc",
    std::filesystem::path hugepage_root = "/sys/kernel/mm/hugepages");

}  // namespace qvac_grid
