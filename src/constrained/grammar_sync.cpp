#include "qvac_grid/constrained/grammar_sync.h"

#include <thread>

namespace qvac_grid {
namespace {
using Frame = std::vector<std::byte>;
void put(Frame& frame, std::uint64_t value) {
  for (int i = 0; i < 8; ++i) frame.push_back(std::byte((value >> (i * 8)) & 255));
}
std::uint64_t get(const Frame& frame, std::size_t offset) {
  std::uint64_t value = 0;
  for (int i = 0; i < 8; ++i)
    value |= std::uint64_t(std::to_integer<unsigned char>(frame.at(offset + i))) << (8 * i);
  return value;
}
void send(scheduler_ipc::Socket& socket, const Frame& frame,
          std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!socket.send_bytes(frame, true)) {
    if (std::chrono::steady_clock::now() >= deadline)
      throw std::runtime_error("grammar queue synchronization send timed out");
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}
Frame receive(scheduler_ipc::Socket& socket, std::chrono::milliseconds timeout,
               std::uint64_t round, std::size_t count) {
  if (!socket.poll(timeout))
    throw std::runtime_error("grammar queue synchronization receive timed out");
  auto frame = socket.receive_bytes();
  if (!frame || frame->size() != count + 16 || get(*frame, 8) != round)
    throw std::runtime_error("grammar queue synchronization round/length mismatch");
  for (std::size_t i = 16; i < frame->size(); ++i)
    if (std::to_integer<unsigned char>((*frame)[i]) > 3)
      throw std::runtime_error("invalid grammar queue synchronization state");
  return std::move(*frame);
}
std::vector<std::uint8_t> states(const Frame& frame) {
  std::vector<std::uint8_t> values;
  for (std::size_t i = 16; i < frame.size(); ++i)
    values.push_back(std::to_integer<std::uint8_t>(frame[i]));
  return values;
}
Frame encode(int rank, std::uint64_t round, const std::vector<std::uint8_t>& values) {
  Frame frame;
  put(frame, rank); put(frame, round);
  for (auto value : values) frame.push_back(std::byte(value));
  return frame;
}
} // namespace

GrammarSync make_grammar_sync(int rank, int world_size,
    scheduler_ipc::Socket* gather, std::vector<scheduler_ipc::Socket*> replies,
    std::chrono::milliseconds timeout) {
  if (world_size <= 1) return {};
  return [rank, world_size, gather, replies = std::move(replies), timeout,
          round = std::uint64_t{0}](std::vector<std::uint8_t>& local) mutable {
    ++round;
    if (rank == 0) {
      std::vector<bool> seen(world_size, false);
      for (int i = 1; i < world_size; ++i) {
        const auto frame = receive(*gather, timeout, round, local.size());
        const auto peer = get(frame, 0);
        if (peer == 0 || peer >= static_cast<std::uint64_t>(world_size) || seen[peer])
          throw std::runtime_error("grammar queue synchronization rank mismatch");
        seen[peer] = true;
        merge_grammar_states(local, states(frame));
      }
      const auto frame = encode(0, round, local);
      for (auto* reply : replies) send(*reply, frame, timeout);
    } else {
      send(*gather, encode(rank, round, local), timeout);
      const auto frame = receive(*replies.at(0), timeout, round, local.size());
      if (get(frame, 0) != 0)
        throw std::runtime_error("grammar queue synchronization entry rank mismatch");
      local = states(frame);
    }
  };
}
} // namespace qvac_grid
