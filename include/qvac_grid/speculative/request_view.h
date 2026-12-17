#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace qvac_grid {
struct Req;
// ScheduleBatch.reqs at the shared worker boundary. Borrowed for one launch;
// the scheduler owns histories and overlap accounting. Padding identities
// never enter origin_input_ids_unpadded.
struct SpeculativeRequestView {
  std::string_view rid;
  std::span<const std::int64_t> origin_input_ids_unpadded, output_ids;
  std::size_t inflight_steps = 1;
  std::int64_t state_slot = 0;
};
[[nodiscard]] SpeculativeRequestView speculative_request_view(
    const Req&, std::int64_t state_slot, std::size_t inflight_steps);
}  // namespace qvac_grid
