#pragma once

#include <c10/core/Device.h>

#include <optional>

namespace qvac_grid {

// Whether the GPUs run in NVIDIA Confidential Computing (CC) mode, from NVML
// once and cached (system CC settings, PPCIE implies CC; else the older CC
// state query). SGLANG_FORCE_CONFIDENTIAL_COMPUTE (EnvBool) overrides the
// detection.
[[nodiscard]] bool is_confidential_compute();
// The EnvBool parse of an override value: nullopt when unset or empty;
// throws std::invalid_argument on anything EnvBool rejects.
[[nodiscard]] std::optional<bool> parse_confidential_compute_override(const char* value);

// Host staging for a CUDA device is pinned, except under CC, where
// host<->device copies go through a bounce buffer and a pinned host-to-device
// copy blocks the host until its stream's queued work finishes; pageable
// staging returns at issue there.
[[nodiscard]] inline bool is_pin_memory_available(const c10::Device& device) {
  return device.is_cuda() && !is_confidential_compute();
}

}  // namespace qvac_grid
