#pragma once

#include "qvac_grid/scheduler/scheduler_ipc.h"
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace qvac_grid {

// The CPU group of the native scheduler's single-stage TP layout. One thread
// uses a group at a time. The scheduler's group borrows its rank sockets and
// runs on the scheduler thread, at startup or between input broadcast and
// result acknowledgement; sockets must outlive the group.
// Background threads use a CustomCpuGroup, which owns separate sockets.
class CpuGroup final {
 public:
  CpuGroup(int rank, int world_size, scheduler_ipc::Socket* gather,
           std::vector<scheduler_ipc::Socket*> replies,
           std::chrono::milliseconds timeout);
  CpuGroup(const CpuGroup&) = delete;
  CpuGroup& operator=(const CpuGroup&) = delete;
  void all_reduce_min(std::span<std::int64_t> values);
  void all_reduce_min(std::span<double> values);
  [[nodiscard]] int rank() const noexcept { return rank_; }
  [[nodiscard]] int world_size() const noexcept { return world_size_; }

 private:
  template<class T> void all_reduce_min_impl(std::span<T> values);
  int rank_, world_size_;
  scheduler_ipc::Socket* gather_;
  std::vector<scheduler_ipc::Socket*> replies_;
  std::chrono::milliseconds timeout_;
  std::uint64_t round_ = 0;
  bool failed_ = false;
};
// Endpoints of a dedicated group: rank 0 binds gather_endpoint and answers
// rank r on reply_endpoints[r - 1].
struct CpuGroupEndpoints {
  int rank = 0;
  int world_size = 1;
  scheduler_ipc::Context* context = nullptr;
  std::string gather_endpoint;
  std::vector<std::string> reply_endpoints;
  std::chrono::milliseconds timeout{30000};
};

// A custom CPU group with its own sockets, used by one background thread (the
// HiCache storage workers). Construct it before the thread starts; closing it
// unbinds the endpoints, so a later group may reuse them.
class CustomCpuGroup final {
 public:
  explicit CustomCpuGroup(const CpuGroupEndpoints& endpoints);
  CustomCpuGroup(const CustomCpuGroup&) = delete;
  CustomCpuGroup& operator=(const CustomCpuGroup&) = delete;
  void all_reduce_min(std::span<std::int64_t> values) { group_->all_reduce_min(values); }
  [[nodiscard]] int rank() const noexcept { return group_->rank(); }
  [[nodiscard]] int world_size() const noexcept { return group_->world_size(); }

 private:
  std::unique_ptr<scheduler_ipc::Socket> gather_;
  std::vector<std::unique_ptr<scheduler_ipc::Socket>> replies_;
  std::unique_ptr<CpuGroup> group_;
};

// create_custom_parallel_group over endpoint sets the launcher reserved for
// this rank. Ranks create and destroy groups in the same order, so a new
// group takes the lowest free set on every rank; destroying a group frees
// its set. Its groups must close before the sets' context.
class CustomCpuGroupFactory final {
 public:
  explicit CustomCpuGroupFactory(std::vector<CpuGroupEndpoints> reserved);
  [[nodiscard]] std::shared_ptr<CustomCpuGroup> create();

 private:
  struct State {
    std::mutex mutex;
    std::vector<CpuGroupEndpoints> reserved;
    std::vector<bool> used;
  };
  std::shared_ptr<State> state_;
};
}  // namespace qvac_grid
