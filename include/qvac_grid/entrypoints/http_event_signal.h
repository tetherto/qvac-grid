#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace qvac_grid {

// One notification source for a batch of independent request queues. Take a
// snapshot before draining queues; a concurrent push cannot be lost between
// that drain and wait().
class HttpEventSignal final {
 public:
  std::uint64_t snapshot() {
    std::lock_guard lock(mutex_);
    return generation_;
  }
  void notify() {
    {
      std::lock_guard lock(mutex_);
      ++generation_;
    }
    ready_.notify_one();
  }
  bool wait(std::uint64_t observed, std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return ready_.wait_for(lock, timeout, [&] { return generation_ != observed; });
  }
 private:
  std::mutex mutex_;
  std::condition_variable ready_;
  std::uint64_t generation_ = 0;
};

}  // namespace qvac_grid
