#pragma once

#include <cstdint>
#include <string_view>

namespace qvac_grid {

// The numeric values are fixed: they are part of the scheduler/worker IPC
// contract.
enum class ForwardMode : std::int32_t {
  EXTEND = 1,
  DECODE = 2,
  MIXED = 3,
  IDLE = 4,
  TARGET_VERIFY = 5,
  DRAFT_EXTEND_V2 = 6,
  PREBUILT = 7,
  SPLIT_PREFILL = 8,
  DLLM_EXTEND = 9,
};

[[nodiscard]] std::string_view to_string(ForwardMode mode);
[[nodiscard]] bool is_prefill(ForwardMode mode,
                              bool include_draft_extend_v2 = false) noexcept;
[[nodiscard]] bool is_extend(ForwardMode mode,
                             bool include_draft_extend_v2 = false) noexcept;
[[nodiscard]] bool
is_context_parallel_extend(ForwardMode mode,
                           bool include_draft_extend_v2 = false) noexcept;
[[nodiscard]] bool is_decode(ForwardMode mode) noexcept;
[[nodiscard]] bool is_mixed(ForwardMode mode) noexcept;
[[nodiscard]] bool is_idle(ForwardMode mode) noexcept;
[[nodiscard]] bool is_decode_or_idle(ForwardMode mode) noexcept;
[[nodiscard]] bool is_target_verify(ForwardMode mode) noexcept;
[[nodiscard]] bool is_draft_extend_v2(ForwardMode mode) noexcept;
[[nodiscard]] bool is_extend_or_draft_extend_or_mixed(
    ForwardMode mode, bool include_draft_extend_v2 = false) noexcept;
[[nodiscard]] bool is_cuda_graph(ForwardMode mode) noexcept;
[[nodiscard]] bool is_cpu_graph(ForwardMode mode) noexcept;
[[nodiscard]] bool is_split_prefill(ForwardMode mode) noexcept;
[[nodiscard]] bool is_extend_without_speculative(ForwardMode mode) noexcept;
[[nodiscard]] bool is_prebuilt(ForwardMode mode) noexcept;
[[nodiscard]] bool is_dllm_extend(ForwardMode mode) noexcept;

enum class CaptureHiddenMode : std::int32_t {
  NULL_MODE = 0,
  LAST = 1,
  FULL = 2,
};

[[nodiscard]] bool need_capture(CaptureHiddenMode mode) noexcept;
[[nodiscard]] bool is_full(CaptureHiddenMode mode) noexcept;
[[nodiscard]] bool is_last(CaptureHiddenMode mode) noexcept;

} // namespace qvac_grid
