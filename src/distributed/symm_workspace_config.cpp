#include "qvac_grid/distributed/symm_workspace.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qvac_grid {
bool WorkspaceCapacity::fits(const WorkspaceRequest& request) const noexcept {
  return request.push_slot_bytes <= push_slot_bytes && request.pull_bytes <= pull_bytes &&
         request.semaphores <= semaphores;
}

WorkspaceCapacity workspace_capacity(const std::vector<WorkspaceRequest>& requests,
                                     std::int64_t sm_count) {
  if (sm_count <= 0) throw std::invalid_argument("symmetric workspace needs a positive SM count");
  WorkspaceCapacity result{1, 0, sm_count};
  for (const auto& request : requests) {
    if (request.owner.empty() || request.push_slot_bytes < 0 || request.pull_bytes < 0 ||
        request.semaphores < 0)
      throw std::invalid_argument("invalid symmetric workspace request");
    result.push_slot_bytes = std::max(result.push_slot_bytes, request.push_slot_bytes);
    result.pull_bytes = std::max(result.pull_bytes, request.pull_bytes);
    result.semaphores = std::max(result.semaphores, request.semaphores);
  }
  const auto align = [](std::int64_t bytes) {
    if (bytes > std::numeric_limits<std::int64_t>::max() - 1023)
      throw std::overflow_error("symmetric workspace alignment overflow");
    return (bytes + 1023) / 1024 * 1024;
  };
  result.push_slot_bytes = align(result.push_slot_bytes);
  result.pull_bytes = align(result.pull_bytes);
  return result;
}
}  // namespace qvac_grid
