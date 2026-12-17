// rank_consensus_checker across two rank processes: identical
// records pass, and one divergent record makes both ranks exit with status 1.

#include "qvac_grid/distributed/rank_consensus_checker.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

using namespace std::chrono_literals;
namespace ipc = qvac_grid::scheduler_ipc;
namespace checker = qvac_grid::rank_consensus_checker;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

int rank_main(int rank, const std::string &gather, const std::string &reply,
              bool diverge) {
  try {
    ipc::Context context;
    checker::configure({rank, 2, &context, gather, {reply}, 10s});
    if (!checker::enabled())
      return 10;
    for (int step = 0; step < 64; ++step) {
      const bool differs = diverge && rank == 1 && step == 40;
      checker::assert_same("plan epoch=" + std::to_string(step) +
                           (differs ? " digest=other" : " digest=same"));
      // Ranks record at their own pace; the drain stays in lock-step.
      if (rank == 1 && step % 16 == 0)
        std::this_thread::sleep_for(2ms);
    }
    bool rejected = false;
    std::thread([&] {
      try {
        checker::assert_same("off the scheduler thread");
      } catch (const std::logic_error &) {
        rejected = true;
      }
    }).join();
    if (!rejected)
      return 11;
    checker::shutdown();
    return checker::enabled() ? 12 : 0;
  } catch (const std::exception &error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    return 13;
  }
}

// Exit statuses of rank 0 and rank 1.
std::pair<int, int> run_group(bool diverge) {
  const ipc::IpcEndpoint gather =
      ipc::IpcEndpoint::unique("qvac-grid-consensus-smoke");
  const ipc::IpcEndpoint reply =
      ipc::IpcEndpoint::unique("qvac-grid-consensus-smoke-reply");
  pid_t children[2];
  for (int rank = 0; rank < 2; ++rank) {
    children[rank] = ::fork();
    require(children[rank] >= 0, "fork failed");
    if (children[rank] == 0) {
      ::_exit(rank_main(rank, gather.endpoint(), reply.endpoint(), diverge));
    }
  }
  int statuses[2];
  for (int rank = 0; rank < 2; ++rank) {
    int status = 0;
    require(::waitpid(children[rank], &status, 0) == children[rank],
            "waitpid failed");
    require(WIFEXITED(status), "a rank did not exit normally");
    statuses[rank] = WEXITSTATUS(status);
  }
  return {statuses[0], statuses[1]};
}

void divergence_delivery() {
  const auto gather = ipc::IpcEndpoint::unique("qvac-grid-consensus-delivery");
  const auto reply = ipc::IpcEndpoint::unique("qvac-grid-consensus-receipt");
  const pid_t child = ::fork();
  require(child >= 0, "fork failed");
  if (child == 0) {
    ipc::Context context;
    checker::configure({0, 2, &context, gather.endpoint(), {reply.endpoint()}, 2s});
    checker::assert_same("one decision");
    checker::shutdown();
    ::_exit(0);
  }
  // A controllable peer withholds its receipt: rank 0 must keep the fatal
  // reply socket alive rather than exiting as soon as send() queues data.
  ipc::Context context;
  ipc::Socket send(context, ipc::SocketType::Push);
  ipc::Socket receive(context, ipc::SocketType::Pull);
  send.connect(gather.endpoint());
  receive.connect(reply.endpoint());
  send.send(ipc::RankConsensus{1, 1, 0, "", true});
  require(receive.poll(2s), "missing count reply");
  (void)receive.receive();
  send.send(ipc::RankConsensus{1, 2, 0, "deliberately different", true});
  require(receive.poll(2s), "missing divergence reply");
  const auto verdict = std::get<ipc::RankConsensus>(receive.receive());
  require(!verdict.agreed, "different records were accepted");
  int status = 0;
  const auto deadline = std::chrono::steady_clock::now() + 200ms;
  while (std::chrono::steady_clock::now() < deadline) {
    require(::waitpid(child, &status, WNOHANG) == 0,
            "rank 0 exited before the divergence receipt");
    std::this_thread::sleep_for(1ms);
  }
  send.send(ipc::RankConsensus{1, 2, 0, verdict.digest, false});
  require(::waitpid(child, &status, 0) == child, "waitpid failed");
  require(WIFEXITED(status) && WEXITSTATUS(status) == 1,
          "acknowledged divergence did not stop rank 0");
}

} // namespace

int main() {
  try {
    ::unsetenv("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER");
    require(!checker::enabled_by_environment(), "the checker is on by default");
    ::setenv("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER", "no", 1);
    require(!checker::enabled_by_environment(), "\"no\" enabled the checker");
    ::setenv("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER", "maybe", 1);
    bool rejected = false;
    try {
      (void)checker::enabled_by_environment();
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "an invalid boolean was accepted");
    // Disabled: recording is a no-op on any thread.
    ::setenv("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER", "0", 1);
    checker::configure({});
    require(!checker::enabled(), "a disabled checker started");
    checker::assert_same("ignored");

    ::setenv("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER", "1", 1);
    divergence_delivery();
    const auto [agree0, agree1] = run_group(false);
    require(agree0 == 0 && agree1 == 0,
            "identical records failed: rank statuses " +
                std::to_string(agree0) + ", " + std::to_string(agree1));
    const auto [diverge0, diverge1] = run_group(true);
    require(diverge0 == 1 && diverge1 == 1,
            "a divergence did not stop both ranks: statuses " +
                std::to_string(diverge0) + ", " + std::to_string(diverge1));
    std::cout << "component=rank_consensus_checker\n"
              << "identical_records_pass=true\n"
              << "divergence_exits_every_rank=true\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
