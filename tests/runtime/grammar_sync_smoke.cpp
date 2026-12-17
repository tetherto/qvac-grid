// Exercise the production host collective with three ranks and skewed arrivals.
#include "qvac_grid/constrained/grammar_sync.h"

#include <sys/wait.h>
#include <unistd.h>
#include <iostream>
#include <thread>

namespace {
namespace ipc = qvac_grid::scheduler_ipc;
using namespace std::chrono_literals;
int run_rank(int rank, const std::string& gather_endpoint,
              const std::vector<std::string>& reply_endpoints) {
  try {
    ipc::Context context;
    ipc::Socket gather(context, rank == 0 ? ipc::SocketType::Pull : ipc::SocketType::Push);
    std::vector<ipc::Socket> sockets;
    std::vector<ipc::Socket*> replies;
    if (rank == 0) {
      gather.bind(gather_endpoint);
      for (const auto& endpoint : reply_endpoints) {
        sockets.emplace_back(context, ipc::SocketType::Push);
        sockets.back().bind(endpoint);
      }
    } else {
      gather.connect(gather_endpoint);
      sockets.emplace_back(context, ipc::SocketType::Pull);
      sockets.back().connect(reply_endpoints.at(rank - 1));
    }
    for (auto& socket : sockets) replies.push_back(&socket);
    auto sync = qvac_grid::make_grammar_sync(rank, 3, &gather, std::move(replies), 5s);
    for (int round = 0; round < 16; ++round) {
      if (rank == 1 && round % 2 == 0) std::this_thread::sleep_for(1ms);
      std::vector<std::uint8_t> states{1, std::uint8_t(rank == round % 3 ? 0 : 1),
                                      std::uint8_t(rank == round % 3 ? 2 : 0)};
      sync(states);
      if (states != std::vector<std::uint8_t>{1, 0, 2}) return 2;
    }
    // Prevent rank 0 exiting before ZeroMQ has delivered the last verdict.
    if (rank == 0) {
      for (int i = 1; i < 3; ++i)
        if (!gather.poll(5s) || !gather.receive_bytes()) return 3;
    } else {
      const std::vector<std::byte> receipt{std::byte{1}};
      if (!gather.send_bytes(receipt)) return 4;
      std::this_thread::sleep_for(10ms);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "grammar rank " << rank << ": " << error.what() << '\n'; return 1;
  }
}
} // namespace

int main() {
  const auto gather = ipc::IpcEndpoint::unique("qvac-grid-grammar");
  auto reply1 = ipc::IpcEndpoint::unique("qvac-grid-grammar-r1");
  auto reply2 = ipc::IpcEndpoint::unique("qvac-grid-grammar-r2");
  std::vector<pid_t> children;
  for (int rank = 0; rank < 3; ++rank) {
    auto pid = ::fork();
    if (pid < 0) return 1;
    if (pid == 0) {
      const auto result = run_rank(rank, gather.endpoint(), {reply1.endpoint(), reply2.endpoint()});
      std::_Exit(result);
    }
    children.push_back(pid);
  }
  bool passed = true;
  for (auto pid : children) {
    int status = 0;
    passed &= ::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
  }
  std::cout << "grammar TP readiness intersection / failure union: " << (passed ? "pass" : "FAIL") << '\n';
  return passed ? 0 : 1;
}
