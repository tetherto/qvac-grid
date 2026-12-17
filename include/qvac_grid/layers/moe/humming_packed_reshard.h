#pragma once

#include "qvac_grid/layers/moe/humming_tp_channels.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace qvac_grid {
// Humming W4A8 packed-K tensors contain a 64-channel K tile in each
// physical row. W4A16 packs a 16-channel K tile per row. In the W4A8
// layout, in each group of four words, the first two describe the
// first 32 K channels. N tiles of 16 channels are contiguous on that row.
class HummingPackedReshard {
 public:
  enum class Layout { W4A8, W4A16 };
  HummingPackedReshard(const at::Tensor& ep, const at::Tensor& tp, int64_t intermediate,
                       bool gate_up, int64_t rank, int64_t rotation,
                       const std::vector<std::array<int64_t,2>>& shapes, Layout layout = Layout::W4A8)
      : ranks_(shapes.size()), rank_(rank), experts_(ep.size(0)), gate_up_(gate_up),
        tile_k_(layout == Layout::W4A16 ? 16 : 64),
        width_(intermediate / std::max<int64_t>(1,ranks_)),
        ep_shape_(ep.sizes().vec()), tp_shape_(tp.sizes().vec()), shapes_(shapes) {
    TORCH_CHECK(ranks_ > 0 && rank >= 0 && rank < ranks_ && rotation >= 0 && rotation < ranks_ &&
                ep.dim() == 3 && tp.dim() == 3 && experts_ > 0 && tp.size(0) == ranks_ * experts_ &&
                ep.scalar_type() == at::kInt && tp.scalar_type() == at::kInt &&
                ep.is_contiguous() && tp.is_contiguous() && intermediate % ranks_ == 0 && width_ > 0 &&
                shapes[rank][0] == tp.size(1) && shapes[rank][1] == tp.size(2),
                "invalid packed Humming expert partition");
    for (int64_t peer = 0; peer < ranks_; ++peer) {
      const auto [rows, cols] = shapes[peer];
      const auto local = humming_tp_rank_width(width_, ranks_, (peer + ranks_ - rotation) % ranks_);
      TORCH_CHECK(gate_up_ ? width_ % 16 == 0 && rows == ep.size(1) &&
                              cols >= 2 * local * words_per_channel() && ep.size(2) >= 2 * intermediate * words_per_channel() :
                            width_ % 32 == 0 && cols == ep.size(2) && cols % 4 == 0 &&
                              rows * tile_k_ >= local && ep.size(1) * tile_k_ >= intermediate,
                  "incompatible packed Humming peer geometry");
      peer_widths_.push_back(local);
      offsets_.push_back(total_);
      send_counts_.push_back(experts_ * rows * cols);
      total_ += send_counts_.back();
    }
    recv_counts_.assign(ranks_, send_counts_[rank]);
    for_humming_tp_channel_band(width_, ranks_, rotation, [&](int64_t first, int64_t n, int64_t global,
                                                    int64_t local, int64_t count) {
      for (int64_t offset = 0; offset < n;) {
        const auto peer = first + offset;
        int64_t length = 1;
        while (offset + length < n && peer + length < ranks_ &&
               shapes_[peer+length] == shapes_[peer] && peer_widths_[peer+length] == peer_widths_[peer])
          ++length;
        bands_.push_back({peer, length, global + offset * count, local, count});
        offset += length;
      }
    });
  }

  template<class Exchange>
  at::Tensor convert(const at::Tensor& source, bool to_tp, Exchange exchange) const {
    auto result = at::empty(to_tp ? tp_shape_ : ep_shape_, source.options());
    convert_into(source, result, to_tp, exchange);
    return result;
  }

  // In TP layout, each EP owner's experts occupy consecutive whole slices.
  // Use exactly those slices on the wire. EP and TP may alias the same slab.
  template<class Exchange>
  void convert_into(const at::Tensor& source, at::Tensor& dest, bool to_tp,
                    Exchange exchange) const {
    TORCH_CHECK(source.sizes() == at::IntArrayRef(to_tp ? ep_shape_ : tp_shape_) &&
                dest.sizes() == at::IntArrayRef(to_tp ? tp_shape_ : ep_shape_) &&
                source.is_contiguous() && dest.is_contiguous() &&
                source.scalar_type() == at::kInt && dest.scalar_type() == at::kInt &&
                source.device() == dest.device(),
                "invalid packed expert exchange buffers");
    auto scratch = at::empty({total_}, source.options());
    if (to_tp) copy_slices(source, scratch, true);
    auto send = (to_tp ? scratch : source).flatten();
    auto recv = (to_tp ? dest : scratch).flatten();
    exchange(recv, send, to_tp ? recv_counts_ : send_counts_, to_tp ? send_counts_ : recv_counts_);
    if (!to_tp) copy_slices(dest, scratch, false);
  }

  // convert_into's exchange as direct copies between ranks' fields, with no
  // receive staging. `ep` is this rank's EP view and `fields[peer]` rank
  // `peer`'s field as seen from this device, at least its TP view's words;
  // fields[rank] aliases `ep`, as every rank's EP and TP views alias its
  // field. To TP, each rank packs its EP view, then writes each peer's
  // packet into that peer's TP view. To EP, each rank reads its packets from
  // every peer's TP view at once (pieces interleaved over the peers), then
  // unpacks them into its EP view. `barrier` orders
  // every rank's copies against the other ranks' reads and writes of their
  // own fields. The words moved are convert_into's.
  template<class Barrier>
  void exchange_in_place(const at::Tensor& ep, bool to_tp, const std::vector<at::Tensor>& fields,
                         Barrier barrier) const {
    TORCH_CHECK(ep.sizes() == at::IntArrayRef(ep_shape_) && ep.is_contiguous() &&
                ep.scalar_type() == at::kInt && static_cast<int64_t>(fields.size()) == ranks_,
                "invalid in-place packed expert exchange");
    for (int64_t peer = 0; peer < ranks_; ++peer)
      TORCH_CHECK(fields[peer].dim() == 1 && fields[peer].scalar_type() == at::kInt &&
                  fields[peer].device() == ep.device() &&
                  fields[peer].numel() >= ranks_ * send_counts_[peer],
                  "invalid peer field for the packed expert exchange");
    auto scratch = at::empty({total_}, ep.options());
    if (to_tp) {
      copy_slices(ep, scratch, true);
      barrier();  // Every rank has packed its EP view; peers may overwrite it.
      for (int64_t step = 1; step <= ranks_; ++step) {
        const auto peer = (rank_ + step) % ranks_;
        const auto count = send_counts_[peer];
        fields[peer].narrow(0, rank_ * count, count).copy_(scratch.narrow(0, offsets_[peer], count));
      }
      barrier();  // Every packet has landed.
      return;
    }
    barrier();  // Every rank's TP view is complete.
    // This rank's packet from each peer sits at rank * count of the peer's
    // TP view and lands at offsets_[peer] of the scratch. Copying one packet
    // after another lets every rank read the same peer at once (or, on the
    // copy engine, lets ranks drift into each other), and the next barrier
    // waits for the slowest. Instead, cut the packets into pieces and copy
    // them round robin over the peers, starting after this rank, with one
    // multi-tensor kernel per batch of pieces: every rank reads every peer
    // at once, as an all-to-all does.
    constexpr int64_t piece = int64_t{1} << 20;  // words
    std::vector<at::Tensor> into, from;
    for (int64_t start = 0, more = 1; more; start += piece) {
      more = 0;
      for (int64_t step = 1; step <= ranks_; ++step) {
        const auto peer = (rank_ + step) % ranks_;
        const auto count = send_counts_[peer];
        if (start >= count) continue;
        const auto words = std::min(piece, count - start);
        into.push_back(scratch.narrow(0, offsets_[peer] + start, words));
        from.push_back(fields[peer].narrow(0, rank_ * count + start, words));
        more = 1;
      }
    }
    at::_foreach_copy_(into, from);
    barrier();  // Every rank has read its packets; each may overwrite its field.
    copy_slices(ep, scratch, false);
  }

 private:
  int64_t words_per_channel() const { return tile_k_ / 8; }

  void copy_slices(const at::Tensor& ep, const at::Tensor& packets, bool to_tp) const {
    const auto& dest = to_tp ? packets : ep;
    const auto logical_words = experts_ * ranks_ *
        (gate_up_ ? ep.size(1) * 2 * width_ * words_per_channel() : width_ * ep.size(2) / tile_k_);
    if (dest.numel() != logical_words) dest.zero_();
    auto copy = [&](const at::Tensor& ep_view, const at::Tensor& tp_view) {
      if (to_tp) tp_view.copy_(ep_view);
      else ep_view.copy_(tp_view);
    };
    for (const auto& [peer, peer_count, global, local, count] : bands_) {
      const auto tp = packets.narrow(0, offsets_[peer], peer_count * send_counts_[peer])
                          .view({peer_count * experts_, shapes_[peer][0], shapes_[peer][1]});
      const auto block = experts_ * tp.stride(0);
      if (gate_up_) {
        const auto words = count * words_per_channel();
        const std::vector<int64_t> shape{peer_count, experts_, 2, ep.size(1), words};
        copy(ep.as_strided(shape, {words, ep.stride(0), ranks_ * width_ * words_per_channel(), ep.stride(1), 1},
                           ep.storage_offset() + global * words_per_channel()),
             tp.as_strided(shape, {block, tp.stride(0), peer_widths_[peer] * words_per_channel(), tp.stride(1), 1},
                           tp.storage_offset() + local * words_per_channel()));
        continue;
      }
      if (tile_k_ == 16) {
        const auto rows = count / tile_k_;
        const std::vector<int64_t> shape{peer_count, experts_, rows, ep.size(2)};
        copy(ep.as_strided(shape, {rows * ep.stride(1), ep.stride(0), ep.stride(1), 1},
                           ep.storage_offset() + global / tile_k_ * ep.stride(1)),
             tp.as_strided(shape, {block, tp.stride(0), tp.stride(1), 1},
                           tp.storage_offset() + local / tile_k_ * tp.stride(1)));
        continue;
      }
      // Each group of four packed words interleaves two 32-channel halves.
      const auto halves = count / 32;
      const int64_t step = halves % 2 ? 2 : 1;
      for (int64_t first = 0; first < std::min(peer_count, step); ++first) {
        const auto peers = (peer_count - first + step - 1) / step;
        for (int64_t parity = 0; parity < std::min<int64_t>(halves, 2); ++parity) {
          const auto ep_half = global / 32 + first * halves + parity;
          const auto tp_half = local / 32 + parity;
          const std::vector<int64_t> shape{peers, experts_, (halves - parity + 1) / 2,
                                           ep.size(2) / 4, 2};
          copy(ep.as_strided(shape, {step * halves / 2 * ep.stride(1), ep.stride(0),
                                     ep.stride(1), 4, 1},
                             ep.storage_offset() + ep_half / 2 * ep.stride(1) + ep_half % 2 * 2),
               tp.as_strided(shape, {step * block, tp.stride(0), tp.stride(1), 4, 1},
                             tp.storage_offset() + first * block + tp_half / 2 * tp.stride(1) +
                                 tp_half % 2 * 2));
        }
      }
    }
  }

  int64_t total_ = 0;
  int64_t ranks_, rank_, experts_;
  bool gate_up_;
  int64_t tile_k_, width_;
  std::vector<int64_t> ep_shape_, tp_shape_, peer_widths_, offsets_, send_counts_, recv_counts_;
  std::vector<std::array<int64_t,2>> shapes_;
  struct Band { int64_t peer, peers, global, local, count; };
  std::vector<Band> bands_;
};
}  // namespace qvac_grid
