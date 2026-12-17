#pragma once

#include "qvac_grid/distributed/parallel_topology.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qvac_grid {

// Process-topology description shared by model adapters, the worker launcher,
// and AOT selection.  A ParallelConfig is deliberately CUDA-free so invalid
// topologies are rejected before any process initializes a CUDA context.
struct ParallelConfig {
  std::int64_t tp_size = 1;
  std::int64_t tp_rank = 0;
  std::int64_t ep_size = 1;
  std::int64_t ep_rank = 0;
  std::int64_t dp_size = 1;
  std::int64_t dp_rank = 0;
  std::int64_t pp_size = 1;
  std::int64_t pp_rank = 0;
  std::int64_t cp_size = 1;
  std::int64_t cp_rank = 0;
  std::int64_t node_count = 1;
  std::int64_t node_rank = 0;
  std::vector<int> local_devices;
  bool same_device_tp2_compatibility = false;
  // Attention replicas divide TP; dp_size continues to count full replicas.
  std::int64_t attn_dp_size = 1;

  [[nodiscard]] static ParallelConfig
  local_tensor_parallel(std::vector<int> devices,
                        bool same_device_tp2 = false) {
    ParallelConfig result;
    result.tp_size = static_cast<std::int64_t>(devices.size());
    result.local_devices = std::move(devices);
    result.same_device_tp2_compatibility = same_device_tp2;
    result.validate_coordinator();
    return result;
  }

  void validate_common() const {
    validate_axis("TP", tp_size, tp_rank);
    validate_axis("EP", ep_size, ep_rank);
    validate_axis("DP", dp_size, dp_rank);
    validate_axis("PP", pp_size, pp_rank);
    validate_axis("CP", cp_size, cp_rank);
    validate_axis("node", node_count, node_rank);
    (void)ParallelTopology(tp_size, attn_dp_size, ep_size);
    if (dp_size != 1 || pp_size != 1 || cp_size != 1) {
      throw std::invalid_argument(
          "this runtime stage requires DP=PP=CP=1");
    }
    // EP subdivides the TP group (moe_ep_size, moe_tp_size = TP / EP),
    // not an additional process-world axis; ParallelTopology checks that EP
    // divides TP. Each model adapter decides which EP layouts it serves.
    if (ep_size != 1 &&
        ep_rank != ParallelTopology(tp_size, attn_dp_size, ep_size).moe_ep_rank(tp_rank))
      throw std::invalid_argument("EP rank must be the TP rank's MoE EP rank (matching EP and TP ranks)");
  }

  void validate_coordinator() const {
    validate_common();
    if (local_devices.size() != static_cast<std::size_t>(tp_size)) {
      throw std::invalid_argument(
          "local device count must equal the TP world size");
    }
    if (same_device_tp2_compatibility) {
      if (tp_size != 2 || local_devices.size() != 2 ||
          local_devices[0] != local_devices[1]) {
        throw std::invalid_argument(
            "same-device compatibility requires exactly two TP ranks on one "
            "device");
      }
      return;
    }
    std::unordered_set<int> unique_devices;
    for (const int device : local_devices) {
      if (device < 0)
        throw std::invalid_argument("CUDA device indices must be non-negative");
      if (!unique_devices.insert(device).second) {
        throw std::invalid_argument(
            "ordinary tensor parallel ranks require distinct CUDA devices");
      }
    }
  }

  void validate_worker() const {
    validate_common();
    if (local_devices.size() != 1) {
      throw std::invalid_argument(
          "a rank worker must be bound to exactly one local CUDA device");
    }
    if (local_devices.front() < 0)
      throw std::invalid_argument("CUDA device indices must be non-negative");
  }

private:
  static void validate_axis(const char *name, std::int64_t size,
                            std::int64_t rank) {
    if (size <= 0)
      throw std::invalid_argument(std::string(name) + " size must be positive");
    if (rank < 0 || rank >= size) {
      throw std::invalid_argument(std::string(name) +
                                  " rank must be in [0, size)");
    }
  }
};

} // namespace qvac_grid
