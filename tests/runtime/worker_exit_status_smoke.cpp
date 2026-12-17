#include "worker_exit_status.h"

#include <cerrno>
#include <csignal>
#include <iostream>
#include <unistd.h>

int main() {
  for (int code : {0, 37, -SIGKILL}) {
    const pid_t child = fork();
    if (child < 0) return 1;
    if (child == 0) {
      if (code < 0) raise(-code);
      _exit(code);
    }
    int status = 0;
    pid_t reaped;
    do { reaped = waitpid(child, &status, 0); }
    while (reaped < 0 && errno == EINTR);
    if (reaped != child) return 1;
    const std::string expected = code < 0
        ? "worker rank 3 terminated by signal 9"
        : "worker rank 3 exited with status " + std::to_string(code);
    if (qvac_grid::worker_exit_status(3, status) != expected) {
      std::cerr << qvac_grid::worker_exit_status(3, status) << '\n';
      return 1;
    }
  }
}
