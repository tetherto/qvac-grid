// The rank consensus checker's background thread and its all-reduces, over a
// dedicated group of rank sockets.

#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/distributed/rank_consensus_checker.h"
#include "qvac_grid/scheduler/scheduler_ipc.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>

namespace qvac_grid::rank_consensus_checker {
namespace {

namespace ipc = scheduler_ipc;

// The background thread's view of the dedicated group.
class Group {
public:
  explicit Group(const SyncGroup &group)
      : rank_(group.rank), world_size_(group.world_size),
        timeout_(group.timeout) {
    if (world_size_ <= 1)
      return;
    if (rank_ == 0) {
      gather_ = std::make_unique<ipc::Socket>(*group.context,
                                              ipc::SocketType::Pull);
      gather_->bind(group.gather_endpoint);
      for (const std::string &endpoint : group.reply_endpoints) {
        replies_.emplace_back(*group.context, ipc::SocketType::Push);
        replies_.back().bind(endpoint);
      }
    } else {
      gather_ = std::make_unique<ipc::Socket>(*group.context,
                                              ipc::SocketType::Push);
      gather_->connect(group.gather_endpoint);
      replies_.emplace_back(*group.context, ipc::SocketType::Pull);
      replies_.back().connect(
          group.reply_endpoints.at(static_cast<std::size_t>(rank_ - 1)));
    }
  }

  std::uint64_t all_reduce_min(std::uint64_t value) {
    if (world_size_ <= 1)
      return value;
    const ipc::RankConsensus answer = exchange(
        {rank_, ++round_, value, "", true},
        [&](const std::vector<ipc::RankConsensus> &peers) {
          std::uint64_t minimum = value;
          for (const ipc::RankConsensus &peer : peers)
            minimum = std::min(minimum, peer.count);
          return ipc::RankConsensus{0, round_, minimum, "", true};
        });
    return answer.count;
  }

  // Whether every rank's digest is the same.
  bool all_agree(const std::string &digest) {
    if (world_size_ <= 1)
      return true;
    const ipc::RankConsensus answer = exchange(
        {rank_, ++round_, 0, digest, true},
        [&](const std::vector<ipc::RankConsensus> &peers) {
          const bool agreed = std::all_of(
              peers.begin(), peers.end(),
              [&](const ipc::RankConsensus &peer) {
                return peer.digest == digest;
              });
          return ipc::RankConsensus{0, round_, 0, digest, agreed};
        });
    return answer.agreed;
  }

private:
  template <typename Reduce>
  ipc::RankConsensus exchange(const ipc::RankConsensus &local,
                              Reduce &&reduce) {
    if (rank_ == 0) {
      std::vector<ipc::RankConsensus> peers;
      std::vector<bool> seen(static_cast<std::size_t>(world_size_), false);
      while (peers.size() + 1 != static_cast<std::size_t>(world_size_)) {
        ipc::RankConsensus peer = receive(*gather_);
        if (peer.rank <= 0 || peer.rank >= world_size_ ||
            seen[static_cast<std::size_t>(peer.rank)] ||
            peer.round != round_) {
          throw std::runtime_error("rank consensus round mismatch");
        }
        seen[static_cast<std::size_t>(peer.rank)] = true;
        peers.push_back(std::move(peer));
      }
      ipc::RankConsensus answer = reduce(peers);
      for (ipc::Socket &reply : replies_)
        reply.send(answer);
      if (!answer.agreed) {
        // ZeroMQ send only queues the verdict; unlike a collective, it need not
        // reach the peers before rank 0 calls _Exit. Keep rank 0 alive until
        // every peer has received the fatal verdict. A missing receipt cannot
        // turn an already established divergence into success.
        std::fill(seen.begin(), seen.end(), false);
        try {
          for (int pending = world_size_ - 1; pending > 0; --pending) {
            const ipc::RankConsensus receipt = receive(*gather_);
            if (receipt.rank <= 0 || receipt.rank >= world_size_ ||
                seen[static_cast<std::size_t>(receipt.rank)] ||
                receipt.round != round_ || receipt.agreed ||
                receipt.digest != answer.digest)
              throw std::runtime_error("invalid divergence receipt");
            seen[static_cast<std::size_t>(receipt.rank)] = true;
          }
        } catch (const std::exception &error) {
          std::cerr << "rank divergence delivery: " << error.what() << '\n';
        }
      }
      return answer;
    }
    gather_->send(local);
    ipc::RankConsensus answer = receive(replies_.front());
    if (answer.rank != 0 || answer.round != round_)
      throw std::runtime_error("rank consensus round mismatch");
    if (!answer.agreed) {
      // The verdict is known locally before acknowledging it, so this rank
      // can exit even if its queued receipt is lost during process teardown.
      try {
        gather_->send(ipc::RankConsensus{rank_, round_, 0, answer.digest, false});
      } catch (const std::exception &error) {
        std::cerr << "rank divergence receipt: " << error.what() << '\n';
      }
    }
    return answer;
  }

  ipc::RankConsensus receive(ipc::Socket &socket) {
    if (!socket.poll(timeout_))
      throw std::runtime_error("a peer did not answer in time");
    ipc::Message message = socket.receive();
    if (!std::holds_alternative<ipc::RankConsensus>(message)) {
      throw std::runtime_error(
          "received " +
          std::string(ipc::message_kind_name(ipc::message_kind(message))));
    }
    return std::get<ipc::RankConsensus>(std::move(message));
  }

  int rank_;
  int world_size_;
  std::chrono::milliseconds timeout_;
  std::uint64_t round_ = 0;
  std::unique_ptr<ipc::Socket> gather_;
  std::vector<ipc::Socket> replies_;
};

void check_for_consensus(Group &group, const std::vector<std::string> &events) {
  std::string concatenated;
  for (const std::string &event : events)
    concatenated += event;
  const std::string digest = sha256_hex(concatenated);
  if (group.all_agree(digest))
    return;
  // Every rank logs, then exits: a TP mismatch must never keep serving.
  std::cerr << "Found rank divergence for " << events.size()
            << " events(s)! local hash: " << digest << ", events = [";
  for (std::size_t index = 0; index < events.size(); ++index)
    std::cerr << (index ? ", " : "") << '\'' << events[index] << '\'';
  std::cerr << "]" << std::endl;
  std::_Exit(1);
}

// Block for the first record, drain the minimum pending count across ranks,
// and compare.
void worker_loop(const SyncGroup &sync) {
  try {
    Group group(sync);
    for (;;) {
      std::optional<std::string> first = detail::take();
      if (!first)
        return;
      const std::uint64_t count = group.all_reduce_min(detail::pending());
      std::vector<std::string> events{std::move(*first)};
      bool shutdown_signaled = false;
      for (std::uint64_t index = 0; index < count; ++index) {
        std::optional<std::string> event = detail::take();
        if (!event) {
          // The sentinel arrived mid-batch: still check what was drained.
          shutdown_signaled = true;
          break;
        }
        events.push_back(std::move(*event));
      }
      check_for_consensus(group, events);
      if (shutdown_signaled)
        return;
    }
  } catch (const std::exception &error) {
    std::cerr << "rank consensus checker stopped: " << error.what() << '\n';
    detail::stop_after_failure();
  }
}

} // namespace

void configure(SyncGroup group) {
  if (!enabled_by_environment())
    return;
  std::cerr << "Rank consensus checker is enabled. The server will suicide "
               "if rank divergence detected.\n";
  detail::start([group = std::move(group)] { worker_loop(group); });
}

} // namespace qvac_grid::rank_consensus_checker
