#pragma once

// Storage prefetch retries. New L3 attempts only (retained staging retries at
// its owner); step deadlines keep TP ranks in lockstep, retries follow queue
// order, and a request past its re-issue budget is admitted with what the
// device holds.

#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace qvac_grid {

class StoragePrefetchRetries {
 public:
  void poll_miss(const std::string& req_id, std::optional<std::int64_t> storage_hit_end = {}) {
    pending_.insert_or_assign(req_id, Retry{false, storage_hit_end, std::nullopt});
  }
  void refetch(const std::string& req_id, std::optional<std::int64_t> storage_hit_end = {}) {
    pending_.insert_or_assign(req_id, Retry{true, storage_hit_end, std::nullopt});
  }
  void cancel(const std::string& req_id) { pending_.erase(req_id); }
  void clear() { pending_.clear(); }
  [[nodiscard]] bool contains(const std::string& req_id) const { return pending_.contains(req_id); }

  // Requests (in waiting-queue order) whose re-issue is due, with the
  // storage hit end a re-issue may assume stored. `waiting_queue` iterates
  // request pointers exposing rid and storage_prefetch_retry_attempts.
  template <typename Queue>
  auto pop_ready(const Queue& waiting_queue, std::int64_t interval, std::int64_t max_attempts) {
    using Ptr = std::decay_t<decltype(*std::begin(waiting_queue))>;
    std::vector<std::pair<Ptr, std::optional<std::int64_t>>> ready;
    ++step_;
    if (std::begin(waiting_queue) == std::end(waiting_queue) || pending_.empty()) return ready;
    // A speculative miss must never delay the queue head.
    const auto& head_id = (*std::begin(waiting_queue))->rid;
    if (auto head = pending_.find(head_id); head != pending_.end() && !head->second.immediate)
      pending_.erase(head);
    bool any_due = false;
    for (const auto& [_, retry] : pending_)
      any_due = any_due || !retry.due_step || *retry.due_step <= step_;
    if (!any_due) return ready;
    for (const auto& req : waiting_queue) {
      auto it = pending_.find(req->rid);
      if (it == pending_.end()) continue;
      if (req->storage_prefetch_retry_attempts >= max_attempts) {
        pending_.erase(it);
        continue;
      }
      auto& retry = it->second;
      if (!retry.immediate) {
        if (interval <= 0) {
          pending_.erase(it);
          continue;
        }
        if (!retry.due_step) retry.due_step = step_ + interval;
        if (*retry.due_step > step_) continue;
      }
      const auto storage_hit_end = retry.storage_hit_end;
      pending_.erase(it);
      ready.emplace_back(req, storage_hit_end);
    }
    return ready;
  }

 private:
  struct Retry {
    bool immediate = false;
    std::optional<std::int64_t> storage_hit_end;
    std::optional<std::int64_t> due_step;
  };
  std::map<std::string, Retry> pending_;
  std::int64_t step_ = 0;
};

}  // namespace qvac_grid
