#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace qvac_grid {

// Requests reach the scheduler in the order their bytes complete. Each
// connection is handled on its own thread, so that order holds only through
// this turnstile: the intake loop numbers every complete request, and a
// handler submits to the scheduler (or, for other endpoints, proceeds) only
// after every lower number has.
class IntakeSequencer {
public:
  [[nodiscard]] std::uint64_t issue() {
    std::lock_guard lock(mutex_);
    return next_issue_++;
  }
  void wait(std::uint64_t ticket) {
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return next_turn_ == ticket; });
  }
  void advance(std::uint64_t ticket) {
    {
      std::lock_guard lock(mutex_);
      if (next_turn_ == ticket)
        ++next_turn_;
    }
    changed_.notify_all();
  }

private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::uint64_t next_issue_ = 0;
  std::uint64_t next_turn_ = 0;
};

// One handler's place in the turnstile: wait() before its first scheduler
// submission, release() right after it (or once the handler knows it submits
// nothing). Released on destruction otherwise.
class IntakeTurn {
public:
  IntakeTurn(IntakeSequencer &sequencer, std::uint64_t ticket)
      : sequencer_(&sequencer), ticket_(ticket) {}
  IntakeTurn(const IntakeTurn &) = delete;
  IntakeTurn &operator=(const IntakeTurn &) = delete;
  ~IntakeTurn() { release(); }
  void wait() {
    if (!released_)
      sequencer_->wait(ticket_);
  }
  void release() {
    if (released_)
      return;
    released_ = true;
    sequencer_->wait(ticket_);
    sequencer_->advance(ticket_);
  }

private:
  IntakeSequencer *sequencer_;
  std::uint64_t ticket_;
  bool released_ = false;
};

}  // namespace qvac_grid
