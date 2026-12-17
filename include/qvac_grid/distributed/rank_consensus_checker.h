#pragma once

// The rank consensus checker, off unless SGLANG_ENABLE_RANK_CONSENSUS_CHECKER
// is set. The scheduler thread records each decision every rank must make
// identically with assert_same(). A background thread drains the records in
// lock-step with the other ranks (the minimum pending count across ranks),
// hashes them and compares the hashes. On a divergence every rank logs its
// records and exits, and the engine's supervisor fails the whole group.

#include <chrono>
#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace qvac_grid::scheduler_ipc {
class Context;
}

namespace qvac_grid::rank_consensus_checker {

// SGLANG_ENABLE_RANK_CONSENSUS_CHECKER, parsed as a case-insensitive boolean
// (true/1/yes/y or false/0/no/n; anything else throws).
[[nodiscard]] bool enabled_by_environment();

// The dedicated group the background thread synchronizes over, apart from
// the scheduler's own sockets.
// Rank 0 gathers on gather_endpoint and answers rank r on
// reply_endpoints[r - 1]; both are bound by rank 0.
struct SyncGroup {
  int rank = 0;
  int world_size = 1;
  scheduler_ipc::Context *context = nullptr;
  std::string gather_endpoint;
  std::vector<std::string> reply_endpoints;
  // A peer that does not answer within this stops the checker.
  std::chrono::milliseconds timeout{30000};
};

// Starts the checker when enabled_by_environment(); the calling thread
// becomes the scheduler thread. No-op otherwise.
void configure(SyncGroup group);
// True between configure() and shutdown() of an enabled checker.
[[nodiscard]] bool enabled() noexcept;
// Records one decision; a no-op unless enabled(). Throws std::logic_error
// when called from a thread other than the scheduler thread.
void assert_same(std::string event);
// Checks what is already recorded, then stops the background thread.
void shutdown() noexcept;

// The record queue the background thread drains. Kept apart from the
// synchronization (rank_consensus_sync.cpp) so that code recording
// decisions, such as the radix cache, needs no IPC.
namespace detail {
// Runs loop on the background thread; the calling thread becomes the
// scheduler thread.
void start(std::function<void()> loop);
// Blocks for the next record; nullopt is shutdown()'s sentinel.
[[nodiscard]] std::optional<std::string> take();
[[nodiscard]] std::size_t pending();
// The background thread stopped early; recording becomes a no-op.
void stop_after_failure() noexcept;
} // namespace detail

} // namespace qvac_grid::rank_consensus_checker
