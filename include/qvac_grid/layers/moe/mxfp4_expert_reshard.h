#pragma once
#include "qvac_grid/layers/moe/method_config.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/layers/moe/humming_tp_channels.h"
#include "qvac_grid/distributed/symmetric_all_to_all.h"

#include <optional>
#include <type_traits>

namespace qvac_grid {
// EP owners hold contiguous full experts. Pack each destination's TP
// intermediate slice, then concatenate source expert blocks in rank order.
// With `symmetric`, the packets move through a SymmetricAllToAll that lives
// only for this call, so loading opens no NCCL point-to-point connections
// (their staging buffers would stay for the life of the communicator).
template<class Weights>
Weights reshard_fp4_experts(const Weights& ep, NcclGroup& group, int64_t rotation,
                            bool symmetric = false) {
  const auto ranks = group.world_size();
  std::optional<SymmetricAllToAll> transport;
  if (symmetric) transport.emplace(group);
  auto exchange = [&](const at::Tensor& weight, bool gate_up, int padding) {
    const auto experts = weight.size(0);
    auto send = humming_tp_expert_packets(weight, ranks, ep.w13.size(1) / 2, gate_up, padding, rotation);
    std::vector<std::int64_t> counts(ranks, experts);
    at::Tensor recv;
    if (transport) {
      recv = transport->exchange(send.reshape({send.size(0), -1}), counts).view(send.sizes());
    } else {
      recv = at::empty_like(send);
      group.all_to_all_single(recv, send, counts, counts);
    }
    const auto width = ep.w13.size(1) / (2 * ranks);
    const auto padded = humming_tp_padded_width(width);
    const auto local = humming_tp_rank_width(width, ranks, (group.rank() + ranks - rotation) % ranks);
    auto result = gate_up
        ? recv.unflatten(1, {2, padded}).narrow(2, 0, local).contiguous().flatten(1, 2)
        : recv.narrow(2, 0, local / (ep.w13.size(1) / (2 * weight.size(2)))).contiguous();
    // The exchange's rows are valid only until its next exchange.
    if (transport && result.is_alias_of(recv)) result = result.clone();
    return result.view(weight.scalar_type());
  };
  constexpr bool nvfp4 = std::is_same_v<Weights, Nvfp4MoeWeights>;
  constexpr int pad_scale = nvfp4 ? 0 : 127;
  Weights tp{};
  tp.w13 = exchange(ep.w13, true, 0);
  tp.w2 = exchange(ep.w2, false, 0);
  tp.s13 = exchange(ep.s13, true, pad_scale);
  tp.s2 = exchange(ep.s2, false, pad_scale);
  if constexpr (nvfp4) {
    auto shape = ep.g13.sizes().vec();
    shape[0] *= ranks;
    tp.g13 = group.all_gather(ep.g13.flatten()).view(shape);
    tp.g2 = group.all_gather(ep.g2).flatten();
  }
  return tp;
}
}  // namespace qvac_grid
