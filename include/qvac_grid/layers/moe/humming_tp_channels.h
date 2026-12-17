#pragma once

#include <ATen/ATen.h>

namespace qvac_grid {
// Indexed W4A8 uses a single activation scale per 128 channels. Put the
// leftover groups on distinct TP ranks and pad each shard to its local
// GEMM width. A final short group has exactly one owner.
inline constexpr int64_t humming_fp8_group_width = 128;

inline int64_t humming_tp_padded_width(int64_t width) {
  return (width + humming_fp8_group_width - 1) / humming_fp8_group_width *
         humming_fp8_group_width;
}

// Rotate which ranks own the extra groups, while keeping the sequence of
// physical ranks in checkpoint channel order. Only the last global group
// may be partial. Empty ranks still receive a padded zero weight shard.
template <class Visit>
void for_humming_tp_channel_band(int64_t width, int64_t ranks, int64_t rotation, Visit visit) {
  TORCH_CHECK(width > 0 && ranks > 0 && rotation >= 0 && rotation < ranks,
              "invalid Humming TP channel partition");
  const auto group = humming_fp8_group_width;
  const auto base = width / group * group;
  const auto remainder = (width - base) * ranks;
  const auto extra_groups = (remainder + group - 1) / group;
  const auto capacity = [&](int64_t rank) {
    const auto owner = (rank + ranks - rotation) % ranks;
    return base + (owner < extra_groups ? group : 0);
  };
  const auto total = width * ranks;
  int64_t global = 0;
  for (int64_t first = 0; first < ranks && global < total;) {
    const auto count = std::min(capacity(first), total - global);
    int64_t end = first + 1;
    while (end < ranks && capacity(end) == count &&
           (end - first + 1) * count <= total - global) ++end;
    if (count) visit(first, end - first, global, 0, count);
    global += (end - first) * count;
    first = end;
  }
}

// Rotate the owners of the remainder between layers. The minimum width
// lets empty ranks participate with zero weights when groups < ranks.
inline int64_t humming_tp_rank_width(int64_t width, int64_t ranks, int64_t logical_rank) {
  const auto group = humming_fp8_group_width;
  const auto base = width / group * group;
  const auto extra_groups = ((width - base) * ranks + group - 1) / group;
  return std::max(group, base + (logical_rank < extra_groups ? group : 0));
}

// Return [destination rank, local expert, N, K]. Two gate/up halves share
// the same channel map as down's K axis, including its packed scale bytes.
inline at::Tensor humming_tp_expert_packets(const at::Tensor& weight, int64_t ranks,
                                             int64_t intermediate, bool gate_up, int padding, int64_t rotation) {
  TORCH_CHECK(weight.dim() == 3 && weight.element_size() == 1 && ranks > 0 &&
              intermediate > 0 && intermediate % ranks == 0, "invalid MXFP4 TP source");
  const auto experts = weight.size(0), n = weight.size(1), k = weight.size(2);
  TORCH_CHECK(k > 0 && (gate_up ? n == 2 * intermediate : intermediate % k == 0),
              "MXFP4 weight geometry disagrees with its intermediate width");
  const auto unit = gate_up ? 1 : intermediate / k;
  const auto width = intermediate / ranks;
  TORCH_CHECK(width % unit == 0, "MXFP4 channel split cuts a stored weight group");
  auto bytes = weight.view(at::kByte);
  const auto padded = humming_tp_padded_width(width);
  auto packets = at::full({ranks, experts, gate_up ? 2 * padded : n,
                           gate_up ? k : padded / unit}, padding, bytes.options());
  for_humming_tp_channel_band(width, ranks, rotation, [&](int64_t first, int64_t peers, int64_t global, int64_t local, int64_t count) {
    TORCH_CHECK(count % unit == 0, "Humming channel band cuts a stored weight group");
    if (gate_up) {
      auto src = bytes.view({experts, 2, intermediate, k}).narrow(2, global, count * peers)
          .unflatten(2, {peers, count}).permute({2, 0, 1, 3, 4});
      packets.narrow(0, first, peers).view({peers, experts, 2, padded, k}).narrow(3, local, count).copy_(src);
    } else {
      auto src = bytes.narrow(2, global / unit, peers * count / unit)
          .unflatten(2, {peers, count / unit}).permute({2, 0, 1, 3});
      packets.narrow(0, first, peers).narrow(3, local / unit, count / unit).copy_(src);
    }
  });
  return packets.flatten(0, 1);
}
}  // namespace qvac_grid
