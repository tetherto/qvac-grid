#pragma once

#include <ATen/ATen.h>
#include <cstdint>
#include <vector>

namespace qvac_grid {

// QSA's immutable sequence/group metadata belongs to a forward, not a layer.
// Replace this owner for each forward; tensor views retain their upload storage.
class QsaExtendPlan {
 public:
  void prepare(const std::vector<std::int32_t>& starts,
               const std::vector<std::int32_t>& lengths,
               const std::vector<std::int64_t>& slots,
               const std::vector<std::int64_t>& prefixes,
               std::int64_t compression_ratio, std::int64_t sequence_capacity,
               std::int64_t prior_rows, bool paged, const at::Device& device);
  void validate_sequences(const std::vector<std::int32_t>& lengths,
                          const std::vector<std::int64_t>& slots,
                          const std::vector<std::int64_t>& prefixes) const;

  at::Tensor lengths, slots_long, slots_int, cu_query, total_lengths, cu_key;
  at::Tensor tail_rows, tail_slots, tail_positions, group_counts, prefix_lengths;
  at::Tensor source_indices, final_group_counts;

 private:
  std::vector<std::int32_t> starts_, lengths_;
  std::vector<std::int64_t> slots_, prefixes_;
  std::int64_t ratio_ = 0, capacity_ = 0, prior_rows_ = 0;
  bool paged_ = false;
};

}  // namespace qvac_grid
