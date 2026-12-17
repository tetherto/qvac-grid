#pragma once
#include <nccl.h>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <poll.h>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#include <stdexcept>
#include <string>
#include <vector>
extern char** environ;

// Each rank execs a fresh process, matching serving ownership and avoiding
// CUDA work in a forked process. Only this test launcher owns several ranks.
inline int launch_test_ranks(char** argv, int world = 2) {
  ncclUniqueId id{};
  if (ncclGetUniqueId(&id) != ncclSuccess)
    throw std::runtime_error("ncclGetUniqueId failed");
  std::string encoded;
  for (std::size_t i = 0; i < sizeof(id); ++i) {
    const auto byte = reinterpret_cast<const unsigned char*>(&id)[i];
    encoded += "0123456789abcdef"[byte >> 4];
    encoded += "0123456789abcdef"[byte & 15];
  }
  struct Children {
    std::vector<pid_t> pids;
    ~Children() {
      for (auto pid : pids) if (pid > 0) ::kill(pid, SIGKILL);
      for (auto pid : pids) if (pid > 0) {
        while (::waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {}
      }
    }
  } children;
  auto set = [](const char* key, const std::string& value) {
    if (::setenv(key, value.c_str(), 1)) throw std::runtime_error("setenv failed");
  };
  set("QVAC_GRID_TP_WORLD_SIZE", std::to_string(world));
  set("QVAC_GRID_NCCL_UNIQUE_ID", encoded);
  for (int rank = 0; rank < world; ++rank) {
    set("QVAC_GRID_TP_RANK", std::to_string(rank));
    pid_t pid;
    if (::posix_spawn(&pid, argv[0], nullptr, nullptr, argv, environ))
      throw std::runtime_error("rank spawn failed");
    children.pids.push_back(pid);
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
  while (true) {
    bool done = true;
    for (auto& pid : children.pids) {
      if (pid <= 0) continue;
      int status;
      const auto result = ::waitpid(pid, &status, WNOHANG);
      if (result < 0 && errno == EINTR) { done = false; continue; }
      if (result < 0) throw std::runtime_error("rank wait failed");
      if (!result) { done = false; continue; }
      pid = -1;
      if (!WIFEXITED(status) || WEXITSTATUS(status)) return 3;
    }
    if (done) return 0;
    if (std::chrono::steady_clock::now() >= deadline)
      throw std::runtime_error("process-rank graph test timed out");
    ::poll(nullptr, 0, 20);
  }
}

