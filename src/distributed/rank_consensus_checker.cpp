#include "qvac_grid/distributed/rank_consensus_checker.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace qvac_grid::rank_consensus_checker {
namespace {

std::mutex mutex;
std::condition_variable available;
// nullopt is the shutdown sentinel.
std::deque<std::optional<std::string>> queue;
bool configured = false;
// configured, readable without the lock: enabled() costs one atomic load.
std::atomic<bool> active{false};
std::thread worker;
std::thread::id scheduler_thread;

} // namespace

bool enabled_by_environment() {
  const char *value = std::getenv("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER");
  if (value == nullptr)
    return false;
  std::string text(value);
  std::transform(text.begin(), text.end(), text.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (text == "true" || text == "1" || text == "yes" || text == "y")
    return true;
  if (text == "false" || text == "0" || text == "no" || text == "n")
    return false;
  throw std::invalid_argument("\"" + text +
                              "\" is not a valid boolean value for "
                              "SGLANG_ENABLE_RANK_CONSENSUS_CHECKER");
}

bool enabled() noexcept { return active.load(std::memory_order_relaxed); }

void assert_same(std::string event) {
  std::lock_guard<std::mutex> lock(mutex);
  if (!configured)
    return;
  // Records from another thread would interleave out of order with the
  // other ranks' and corrupt the lock-step drain.
  if (std::this_thread::get_id() != scheduler_thread) {
    throw std::logic_error(
        "rank_consensus_checker::assert_same must be called from the "
        "scheduler thread");
  }
  queue.emplace_back(std::move(event));
  available.notify_one();
}

void shutdown() noexcept {
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (!worker.joinable())
      return;
    configured = false;
    active.store(false);
    queue.emplace_back(std::nullopt);
    available.notify_one();
  }
  worker.join();
  std::lock_guard<std::mutex> lock(mutex);
  queue.clear();
}

namespace detail {

void start(std::function<void()> loop) {
  std::lock_guard<std::mutex> lock(mutex);
  if (configured || worker.joinable())
    throw std::logic_error("the rank consensus checker is already configured");
  queue.clear();
  scheduler_thread = std::this_thread::get_id();
  configured = true;
  active.store(true);
  worker = std::thread(std::move(loop));
}

std::optional<std::string> take() {
  std::unique_lock<std::mutex> lock(mutex);
  available.wait(lock, [] { return !queue.empty(); });
  std::optional<std::string> event = std::move(queue.front());
  queue.pop_front();
  return event;
}

std::size_t pending() {
  std::lock_guard<std::mutex> lock(mutex);
  return queue.size();
}

void stop_after_failure() noexcept {
  std::lock_guard<std::mutex> lock(mutex);
  configured = false;
  active.store(false);
  queue.clear();
}

} // namespace detail

} // namespace qvac_grid::rank_consensus_checker
