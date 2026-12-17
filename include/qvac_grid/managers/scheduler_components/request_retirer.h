#pragma once

#include "qvac_grid/managers/scheduler_components/request_list.h"

namespace qvac_grid {
struct ResourceRelease;

// The logical retirement boundary. Its release record is consumed by the
// SchedulerLoop after the last launched reader/writer completes; clearing a
// Req's accounting never frees a device row early. Retraction releases the
// accounting without ending ownership: the caller moves the request back to
// Waiting. Physical cache/runner release stays in the loop's result consumer.
class RequestRetirer final {
public:
  [[nodiscard]] static ResourceRelease release(const std::shared_ptr<Req>& req);
  [[nodiscard]] static ResourceRelease retract(const std::shared_ptr<Req>& req);
  // Unadmitted errors and final-output settlement have no device allocation.
  static void settle_output(const std::shared_ptr<Req>& req) noexcept;
};
} // namespace qvac_grid
