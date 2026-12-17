#include "qvac_grid/distributed/cpu_group.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <thread>
#include <type_traits>

namespace qvac_grid {
namespace {
using Frame = std::vector<std::byte>;
using Clock = std::chrono::steady_clock;
// Disjoint from scheduler/grammar frames, including for zero-width rounds.
constexpr std::uint64_t magic = 0x51474350554d494eULL;
void put(Frame& frame, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) frame.push_back(std::byte((value >> (8 * i)) & 255));
}
std::uint64_t get(const Frame& frame, std::size_t offset) {
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i)
    value |= std::uint64_t(std::to_integer<unsigned char>(frame.at(offset + i))) << (8 * i);
  return value;
}
template<class T> constexpr std::uint64_t frame_magic() {
  return magic + (std::is_same_v<T, double> ? 1 : 0);
}
template<class T>
Frame encode(int rank, std::uint64_t round, std::span<const T> values) {
  Frame frame;
  put(frame, frame_magic<T>()); put(frame, rank); put(frame, round);
  for (auto value : values) put(frame, std::bit_cast<std::uint64_t>(value));
  return frame;
}
void send(scheduler_ipc::Socket& socket, const Frame& frame, Clock::time_point deadline) {
  while (!socket.send_bytes(frame, true)) {
    if (Clock::now() >= deadline) throw std::runtime_error("CPU group send timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
Frame receive(scheduler_ipc::Socket& socket, Clock::time_point deadline,
              std::uint64_t round, std::size_t count, std::uint64_t expected_magic) {
  const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now());
  if (remaining.count() <= 0 || !socket.poll(remaining))
    throw std::runtime_error("CPU group receive timed out");
  auto frame = socket.receive_bytes();
  if (!frame || frame->size() < 24 || (frame->size() - 24) / 8 != count ||
      (frame->size() - 24) % 8 || get(*frame, 0) != expected_magic || get(*frame, 16) != round)
    throw std::runtime_error("CPU group protocol/round/length mismatch");
  return std::move(*frame);
}
}  // namespace

CpuGroup::CpuGroup(int rank, int world_size, scheduler_ipc::Socket* gather,
                   std::vector<scheduler_ipc::Socket*> replies,
                   std::chrono::milliseconds timeout)
    : rank_(rank), world_size_(world_size), gather_(gather),
      replies_(std::move(replies)), timeout_(timeout) {
  if (world_size < 1 || rank < 0 || rank >= world_size || timeout.count() <= 0)
    throw std::invalid_argument("CPU group has invalid rank/world/timeout");
  if (world_size == 1) return;
  if (!gather || gather->type() != (rank == 0 ? scheduler_ipc::SocketType::Pull : scheduler_ipc::SocketType::Push) ||
      replies_.size() != static_cast<std::size_t>(rank == 0 ? world_size - 1 : 1))
    throw std::invalid_argument("CPU group has invalid gather/reply sockets");
  for (auto* socket : replies_)
    if (!socket || socket->type() != (rank == 0 ? scheduler_ipc::SocketType::Push : scheduler_ipc::SocketType::Pull))
      throw std::invalid_argument("CPU group has invalid reply socket direction");
}

void CpuGroup::all_reduce_min(std::span<std::int64_t> values) {
  all_reduce_min_impl(values);
}
void CpuGroup::all_reduce_min(std::span<double> values) {
  all_reduce_min_impl(values);
}

template<class T>
void CpuGroup::all_reduce_min_impl(std::span<T> values) {
  if (failed_) throw std::runtime_error("CPU group cannot be reused after a failed collective");
  if (world_size_ == 1) return;
  try {
    if (round_ == std::numeric_limits<std::uint64_t>::max())
      throw std::overflow_error("CPU group exhausted collective sequence numbers");
    ++round_;
    const auto deadline = Clock::now() + timeout_;
    // Publish only a complete result; a peer failure leaves the caller's
    // counts/digest untouched and poisons this group until rank shutdown.
    std::vector<T> reduced(values.begin(), values.end());
    if (rank_ == 0) {
      std::vector<bool> seen(static_cast<std::size_t>(world_size_), false);
      for (int i = 1; i < world_size_; ++i) {
        const auto frame = receive(*gather_, deadline, round_, values.size(), frame_magic<T>());
        const auto peer = get(frame, 8);
        if (peer == 0 || peer >= static_cast<std::uint64_t>(world_size_) || seen[peer])
          throw std::runtime_error("CPU group duplicate/out-of-range rank");
        seen[peer] = true;
        for (std::size_t j = 0; j < reduced.size(); ++j)
          reduced[j] = std::min(reduced[j], std::bit_cast<T>(get(frame, 24 + j * 8)));
      }
      const auto frame = encode<T>(0, round_, reduced);
      for (auto* reply : replies_) send(*reply, frame, deadline);
    } else {
      send(*gather_, encode<T>(rank_, round_, values), deadline);
      const auto frame = receive(*replies_.front(), deadline, round_, values.size(), frame_magic<T>());
      if (get(frame, 8) != 0) throw std::runtime_error("CPU group invalid source rank");
      for (std::size_t j = 0; j < reduced.size(); ++j)
        reduced[j] = std::bit_cast<T>(get(frame, 24 + j * 8));
    }
    std::copy(reduced.begin(), reduced.end(), values.begin());
  } catch (...) {
    failed_ = true;
    throw;
  }
}

CustomCpuGroup::CustomCpuGroup(const CpuGroupEndpoints& e) {
  if (e.world_size < 1 || e.rank < 0 || e.rank >= e.world_size)
    throw std::invalid_argument("custom CPU group has invalid rank/world");
  std::vector<scheduler_ipc::Socket*> replies;
  if (e.world_size > 1) {
    if (!e.context || e.reply_endpoints.size() != static_cast<std::size_t>(e.world_size - 1))
      throw std::invalid_argument("custom CPU group needs a context and one reply endpoint per peer");
    using scheduler_ipc::Socket;
    using scheduler_ipc::SocketType;
    if (e.rank == 0) {
      gather_ = std::make_unique<Socket>(*e.context, SocketType::Pull);
      gather_->bind(e.gather_endpoint);
      for (const auto& endpoint : e.reply_endpoints) {
        replies_.push_back(std::make_unique<Socket>(*e.context, SocketType::Push));
        replies_.back()->bind(endpoint);
      }
    } else {
      gather_ = std::make_unique<Socket>(*e.context, SocketType::Push);
      gather_->connect(e.gather_endpoint);
      replies_.push_back(std::make_unique<Socket>(*e.context, SocketType::Pull));
      replies_.back()->connect(e.reply_endpoints.at(static_cast<std::size_t>(e.rank - 1)));
    }
    for (auto& socket : replies_) replies.push_back(socket.get());
  }
  group_ = std::make_unique<CpuGroup>(e.rank, e.world_size, gather_.get(), std::move(replies), e.timeout);
}

CustomCpuGroupFactory::CustomCpuGroupFactory(std::vector<CpuGroupEndpoints> reserved)
    : state_(std::make_shared<State>()) {
  for (const auto& set : reserved)
    if (set.world_size != reserved.front().world_size || set.rank != reserved.front().rank)
      throw std::invalid_argument("custom CPU group endpoint sets disagree on rank/world");
  state_->reserved = std::move(reserved);
  state_->used.assign(state_->reserved.size(), false);
}

std::shared_ptr<CustomCpuGroup> CustomCpuGroupFactory::create() {
  std::lock_guard lock(state_->mutex);
  const auto free = std::find(state_->used.begin(), state_->used.end(), false);
  if (free == state_->used.end())
    throw std::runtime_error("no free custom CPU group: the launcher reserved " +
                             std::to_string(state_->reserved.size()));
  const auto index = static_cast<std::size_t>(free - state_->used.begin());
  auto group = std::make_unique<CustomCpuGroup>(state_->reserved[index]);
  state_->used[index] = true;
  // The set is reusable once the group has closed its sockets.
  return {group.release(), [state = state_, index](CustomCpuGroup* closing) {
    delete closing;
    std::lock_guard lock(state->mutex);
    state->used[index] = false;
  }};
}
}  // namespace qvac_grid
