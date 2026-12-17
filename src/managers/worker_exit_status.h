#pragma once

#include <string>
#include <sys/wait.h>

namespace qvac_grid {
inline std::string worker_exit_status(int rank, int status) {
  std::string detail = "worker rank " + std::to_string(rank);
  if (WIFSIGNALED(status))
    return detail + " terminated by signal " + std::to_string(WTERMSIG(status));
  if (WIFEXITED(status))
    return detail + " exited with status " + std::to_string(WEXITSTATUS(status));
  return detail + " wait status " + std::to_string(status);
}
} // namespace qvac_grid
