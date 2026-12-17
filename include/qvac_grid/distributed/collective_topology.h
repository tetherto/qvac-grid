#pragma once

// Host and device queries the collective setup makes before it picks an
// all-reduce implementation, for the devices of one coordinating process.

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace qvac_grid {

// The token capacity of the FlashInfer all-reduce workspace.
inline constexpr std::int64_t kFuseAllreduceMaxBatchSize = 2048;

// cudaDeviceCanAccessPeer between every pair of devices.
[[nodiscard]] bool cuda_peer_access_available(const std::vector<int>& devices);
// cudaDeviceEnablePeerAccess between every pair; throws when unavailable.
void enable_cuda_peer_access(const std::vector<int>& devices);

// custom_all_reduce_utils.is_full_nvlink: NVML reports NVLink P2P between
// every pair (the devices are matched to NVML by PCI bus ID). False when
// NVML is unavailable.
[[nodiscard]] bool is_full_nvlink(const std::vector<int>& devices);

// flashinfer.comm.mnnvl.is_mnnvl_fabric_supported.
[[nodiscard]] bool is_mnnvl_fabric_supported(int device);

// True when the devices support CUDA multicast objects (NVLS) and one can be
// created across all of them: the condition under which symmetric memory
// exposes a multicast pointer.
[[nodiscard]] bool cuda_multicast_available(const std::vector<int>& devices);

// The FlashInfer TRT-LLM all-reduce workspace sizes before the
// allocation-granularity rounding: the buffer, flag and Lamport sizes, each
// rounded to 2 MiB.
[[nodiscard]] std::array<std::uint64_t, 3> flashinfer_trtllm_workspace_buffer_sizes(
    std::int64_t world_size, std::int64_t max_token_num, std::int64_t hidden_dim,
    std::int64_t element_size);

// Every device probes the TRT-LLM workspace's handle type, allocation
// granularity, multicast granularity and cuMemCreate sequence, and the
// devices vote; one failure skips FlashInfer all-reduce fusion everywhere.
struct FlashinferWorkspacePreflight {
  bool proceed = false;
  std::string reason;  // why the probe failed, empty on success
  std::uint64_t probe_bytes = 0;
};
[[nodiscard]] FlashinferWorkspacePreflight flashinfer_workspace_preflight(
    const std::vector<int>& devices, std::int64_t max_token_num, std::int64_t hidden_dim,
    std::int64_t element_size);

}  // namespace qvac_grid
