#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace qvac_grid {

// Parallel group sizes, ranks and ordering. One node, one replica,
// PP=CP=MoE-DP=1. Attention DP and expert parallelism subdivide TP
// independently; neither multiplies the process world.
// Describes topology, not a model/backend's supported serving layouts.
class ParallelTopology final {
 public:
  ParallelTopology(std::int64_t tp_size, std::int64_t attn_dp_size = 1,
                   std::int64_t moe_ep_size = 1)
      : tp_size_(tp_size), attn_dp_size_(attn_dp_size), moe_ep_size_(moe_ep_size) {
    if (tp_size <= 0 || attn_dp_size <= 0 || moe_ep_size <= 0)
      throw std::invalid_argument("TP, attention DP and MoE EP sizes must be positive");
    if (tp_size % attn_dp_size != 0)
      throw std::invalid_argument("TP size must be divisible by attention DP size");
    if (tp_size % moe_ep_size != 0)
      throw std::invalid_argument("TP size must be divisible by MoE EP size");
  }

  [[nodiscard]] std::int64_t tp_size() const { return tp_size_; }
  [[nodiscard]] std::int64_t attn_dp_size() const { return attn_dp_size_; }
  [[nodiscard]] std::int64_t attn_tp_size() const { return tp_size_ / attn_dp_size_; }
  [[nodiscard]] std::int64_t moe_ep_size() const { return moe_ep_size_; }
  [[nodiscard]] std::int64_t moe_tp_size() const { return tp_size_ / moe_ep_size_; }
  [[nodiscard]] std::int64_t attn_tp_rank(std::int64_t rank) const {
    check_rank(rank);
    return rank % attn_tp_size();
  }
  [[nodiscard]] std::int64_t attn_dp_rank(std::int64_t rank) const {
    check_rank(rank);
    return rank / attn_tp_size();
  }
  [[nodiscard]] std::int64_t moe_tp_rank(std::int64_t rank) const {
    check_rank(rank);
    return rank % moe_tp_size();
  }
  [[nodiscard]] std::int64_t moe_ep_rank(std::int64_t rank) const {
    check_rank(rank);
    return rank / moe_tp_size();
  }
  // The controller sends each attention shard's requests to its TP leader.
  [[nodiscard]] std::int64_t scheduler_leader(std::int64_t dp_rank) const {
    if (dp_rank < 0 || dp_rank >= attn_dp_size_)
      throw std::invalid_argument("attention DP rank must be in [0, attention DP size)");
    return dp_rank * attn_tp_size();
  }
  [[nodiscard]] std::vector<std::int64_t> attn_tp_ranks(std::int64_t rank) const {
    return contiguous(scheduler_leader(attn_dp_rank(rank)), attn_tp_size());
  }
  [[nodiscard]] std::vector<std::int64_t> moe_tp_ranks(std::int64_t rank) const {
    return contiguous(moe_ep_rank(rank) * moe_tp_size(), moe_tp_size());
  }
  [[nodiscard]] std::vector<std::int64_t> moe_ep_ranks(std::int64_t rank) const {
    std::vector<std::int64_t> result;
    const auto first = moe_tp_rank(rank);
    for (std::int64_t ep = 0; ep < moe_ep_size_; ++ep)
      result.push_back(first + ep * moe_tp_size());
    return result;
  }

 private:
  void check_rank(std::int64_t rank) const {
    if (rank < 0 || rank >= tp_size_)
      throw std::invalid_argument("TP rank must be in [0, TP size)");
  }
  static std::vector<std::int64_t> contiguous(std::int64_t first, std::int64_t size) {
    std::vector<std::int64_t> result;
    for (std::int64_t i = 0; i < size; ++i) result.push_back(first + i);
    return result;
  }
  std::int64_t tp_size_, attn_dp_size_, moe_ep_size_;
};

}  // namespace qvac_grid
