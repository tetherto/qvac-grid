#include "qvac_grid/layers/moe/humming_packed_reshard.h"
#include "qvac_grid/layers/moe/expert_layout_readers.h"
#include "qvac_grid/layers/moe/humming_split_input.h"
#include "qvac_grid/layers/moe/expert_scale_image.h"
#include <barrier>
#include <future>
#include <numeric>
#include <ATen/Parallel.h>

using namespace qvac_grid;

// Independent oracle: assign whole group IDs to owners, then clip the last
// group's channel indices at the actual checkpoint width.
std::vector<int64_t> reference_channels(int ranks, int rank, int width, int rotation) {
  const int total = ranks * width, groups = (total + 127) / 128;
  std::vector<int> group_counts(ranks, groups / ranks);
  for (int i = 0; i < groups % ranks; ++i) ++group_counts[(rotation + i) % ranks];
  const int first = 128 * std::accumulate(group_counts.begin(), group_counts.begin() + rank, 0);
  std::vector<int64_t> channels;
  for (int c = first; c < std::min(total, first + 128 * group_counts[rank]); ++c)
    channels.push_back(c);
  return channels;
}

void check_source_packets(int ranks, int width, int rotation) {
  const int intermediate = ranks * width;
  for (int unit : {1, 2, 16, 32}) {
    const bool gate = unit == 1;
    const int n = gate ? 2 * intermediate : 8;
    const int k = gate ? 8 : intermediate / unit;
    auto source = at::randint(256, {3, n, k}, at::kByte);
    for (int pad : {0, 127}) {
      auto packets = humming_tp_expert_packets(source, ranks, intermediate, gate, pad, rotation);
      const int padded = ((width + 127) / 128) * 128;
      for (int rank = 0; rank < ranks; ++rank) {
        auto channels = reference_channels(ranks, rank, width, rotation);
        auto actual = packets.narrow(0, rank * 3, 3);
        auto expected = at::full_like(actual, pad);
        for (int half = 0; half < (gate ? 2 : 1); ++half)
          for (int i = 0; i < static_cast<int>(channels.size()); i += unit)
            expected.select(gate ? 1 : 2, (half * padded + i) / unit)
                .copy_(source.select(gate ? 1 : 2, (half * intermediate + channels[i]) / unit));
        TORCH_CHECK(actual.equal(expected));
      }
    }
  }
}

// Each physical word encodes its global expert, N tile, K half-tile,
// lane and position in the lane. Generate each layout independently.
at::Tensor fixture(int ranks,int rank,int experts,int width,bool gate,bool tp,int rotation, HummingPackedReshard::Layout layout) {
  const auto channels = reference_channels(ranks, rank, width, rotation);
  int count = tp ? experts*ranks : experts;
  int padded = std::max(128, int((channels.size() + 127) / 128 * 128));
  if (layout == HummingPackedReshard::Layout::W4A16) {
    // BF16 input packs sixteen K channels in a row and two words per N channel.
    const int intermediate = tp ? padded : width * ranks;
    const int rows = gate ? 4 : intermediate / 16;
    const int cols = gate ? 4 * intermediate : 128;
    auto packed = at::zeros({count, rows, cols}, at::kInt);
    auto* out = packed.data_ptr<int32_t>();
    for (int e = 0; e < count; ++e) for (int k = 0; k < rows; ++k) {
      for (int n = 0; n < cols; ++n) {
        const int c = gate ? (n / 2) % intermediate : k * 16;
        if (tp && c >= static_cast<int>(channels.size())) continue;
        const int channel = tp ? channels[c] : c;
        const int global_n = gate ? 2 * (n / (2 * intermediate) * ranks * width + channel) + n % 2 : n;
        const int global_k = gate ? k : channel / 16;
        out[(e * rows + k) * cols + n] =
            1 + ((e + (tp ? 0 : rank * experts)) * 256 + global_k) * 16384 + global_n;
      }
    }
    return packed;
  }
  int logical_n = gate ? 2*(tp?padded:width*ranks)/16 : 4;
  int logical_k = gate ? 4 : (tp?padded:width*ranks)/32;
  int tiles_n = (logical_n+3)/4*4;
  int pairs_k = (logical_k+1)/2;
  auto result=at::zeros({count,pairs_k,tiles_n*128},at::kInt);
  int32_t* words=result.data_ptr<int32_t>();
  for (int e=0;e<count;++e) for (int k=0;k<logical_k;++k) for (int n=0;n<logical_n;++n) {
    if (tp && (gate ? (n * 16) % padded : k * 32) >= static_cast<int>(channels.size())) continue;
    const int global_e=e+(tp?0:rank*experts);
    const int global_k=(!gate && tp) ? channels[k * 32] / 32 : k;
    int global_n=n;
    if (gate && tp) {
      int half=n/(padded/16);
      global_n=half*ranks*width/16 + channels[(n % (padded/16)) * 16]/16;
    }
    for (int lane=0;lane<32;++lane) for (int word=0;word<2;++word) {
      const int dst=(((e*pairs_k+k/2)*tiles_n+n)*32+lane)*4+(k%2)*2+word;
      words[dst]=1+(((global_e*128+global_k)*256+global_n)*32+lane)*2+word;
    }
  }
  return result;
}

#include "qvac_grid/layers/moe/draft_expert_policy.h"
#include "qvac_grid/layers/moe/adaptive_expert_layout.h"
int main() {
  {
    using qvac_grid::use_tensor_parallel_experts;
    const std::array<int64_t, 4> isolated{0, 13, 0, 0}, shared{0, 10, 0, 3}, idle{};
    TORCH_CHECK(!use_tensor_parallel_experts(13, 12, shared));
    TORCH_CHECK(use_tensor_parallel_experts(13, 12, isolated));
    TORCH_CHECK(!use_tensor_parallel_experts(13, 12));
    TORCH_CHECK(use_tensor_parallel_experts(13, 12, isolated));
    TORCH_CHECK(use_tensor_parallel_experts(12, 12, shared));
    TORCH_CHECK(!use_tensor_parallel_experts(13, 12, idle));
  }
  TORCH_CHECK(qvac_grid::use_tensor_parallel_humming_draft("humming_adaptive", ""));
  TORCH_CHECK(!qvac_grid::use_tensor_parallel_humming_draft("humming", ""));
  TORCH_CHECK(!qvac_grid::use_tensor_parallel_humming_draft("humming_adaptive", "humming"));
  TORCH_CHECK(!qvac_grid::use_tensor_parallel_humming_draft("humming_adaptive", "humming_adaptive"));
  auto first = at::arange(23, at::kByte);
  auto second = at::arange(14, at::kShort).view({2, 7});
  for (int offset : {23, 65}) {
    auto packed = pack_expert_scale_image(first, second, offset, false);
    TORCH_CHECK(packed.numel() == offset + 28);
    TORCH_CHECK(packed.narrow(0, 0, 23).equal(first));
    TORCH_CHECK(packed.narrow(0, 23, offset-23).count_nonzero().item<int>() == 0);
    TORCH_CHECK(packed.narrow(0, offset, 28).equal(second.view(at::kByte).flatten()));
  }
  for (int width : {32, 128, 160, 288}) {
    const auto padded = (width + 127) / 128 * 128;
    auto rows = at::randn({7, 2 * width + 9});
    auto reference = rows.narrow(1, 0, 2 * width).chunk(2, 1);
    auto split = humming_split_input(rows, width, padded).chunk(2, 1);
    auto activate = [](const auto& halves) {
      return at::silu(halves.front().clamp_max(2)).to(at::kBFloat16) * halves.back().clamp(-2, 2).to(at::kBFloat16);
    };
    auto expected = at::constant_pad_nd(activate(reference), {0, padded - width});
    auto actual = activate(split);
    TORCH_CHECK(actual.narrow(1, 0, width).equal(expected.narrow(1, 0, width)));
    TORCH_CHECK(actual.view({7,-1,128}).abs().amax(-1).equal(expected.view({7,-1,128}).abs().amax(-1)));
  }
  ExpertLayoutReaders<int> streams;
  TORCH_CHECK(streams.add(3) && !streams.add(3) && streams.add(5));
  std::vector<int> dependencies;
  auto wait = [&](int reader) { dependencies.push_back(reader); };
  streams.before_write(5, wait);
  TORCH_CHECK(dependencies == std::vector<int>{3} && !streams.add(5));
  TORCH_CHECK(streams.add(3) && streams.add(7));
  dependencies.clear();
  streams.before_write(9, wait);
  TORCH_CHECK((dependencies == std::vector<int>{5, 3, 7}) && !streams.add(9));
  dependencies.clear();
  streams.before_write(9, wait);
  TORCH_CHECK(dependencies.empty());
  at::set_num_threads(1);
  for (int ranks : {1,2,3,4,8}) for (int width : {32,128,160,224,256,288})
    for (int rotation = 0; rotation < ranks; ++rotation) check_source_packets(ranks, width, rotation);
  for (int ranks : {1,2,4,8}) for (int width : {32,64,96,288}) for (bool gate : {false,true}) {
    for (auto layout : {HummingPackedReshard::Layout::W4A8, HummingPackedReshard::Layout::W4A16})
    for (int rotation : {0, ranks - 1}) {
    const int experts = 3;
    std::barrier barrier(ranks);
    std::vector<at::Tensor> messages(ranks), slabs(ranks);
    std::vector<std::vector<int64_t>> sizes(ranks);
    std::vector<std::future<bool>> workers;
    for (int rank=0;rank<ranks;++rank) workers.push_back(std::async(std::launch::async,[&,rank] {
      auto ep=fixture(ranks,rank,experts,width,gate,false,rotation,layout);
      auto tp=fixture(ranks,rank,experts,width,gate,true,rotation,layout);
      std::vector<std::array<int64_t, 2>> shapes;
      for (int peer=0; peer<ranks; ++peer) {
        auto sample=fixture(ranks,peer,experts,width,gate,true,rotation,layout);
        shapes.push_back({sample.size(1),sample.size(2)});
      }
      HummingPackedReshard map(ep,tp,width*ranks,gate,rank,rotation,shapes,layout);
      int calls = 0;
      auto exchange=[&](at::Tensor& recv,const at::Tensor& send, const auto& recv_counts, const auto& send_counts) {
        ++calls;
        messages[rank]=send;
        sizes[rank]=send_counts;
        barrier.arrive_and_wait();
        int64_t dest = 0;
        for (int peer=0;peer<ranks;++peer) {
          TORCH_CHECK(recv_counts[peer] == sizes[peer][rank]);
          auto offset=std::accumulate(sizes[peer].begin(), sizes[peer].begin()+rank, int64_t{0});
          recv.narrow(0,dest,recv_counts[peer]).copy_(messages[peer].narrow(0,offset,recv_counts[peer]));
          dest += recv_counts[peer];
        }
        barrier.arrive_and_wait();
      };
      auto actual_tp=map.convert(ep,true,exchange);
      auto actual_ep=map.convert(tp,false,exchange);
      // Exercise both graph views overlapping at a nonzero storage offset.
      auto slab = at::full({std::max(ep.numel(), tp.numel()) + 3}, -7, ep.options());
      auto ep_view = slab.narrow(0, 2, ep.numel()).view_as(ep);
      auto tp_view = slab.narrow(0, 2, tp.numel()).view_as(tp);
      ep_view.copy_(ep);
      map.convert_into(ep_view, tp_view, true, exchange);
      const bool correct_tp = tp_view.equal(tp);
      map.convert_into(tp_view, ep_view, false, exchange);
      const bool exchanged = calls == 4 && correct_tp && ep_view.equal(ep) && actual_tp.equal(tp) &&
                             actual_ep.equal(ep) && slab[0].item<int>() == -7 && slab[-1].item<int>() == -7;
      // exchange_in_place: every rank's field is visible to every rank, as
      // peer-mapped slabs are; each rank writes into and reads from the
      // others' TP views directly. Fields start at different offsets.
      const int64_t start = 1 + rank;
      auto field = at::full({start + std::max(ep.numel(), tp.numel()) + 3}, -9, ep.options());
      slabs[rank] = field;
      barrier.arrive_and_wait();
      std::vector<at::Tensor> fields;
      for (int peer = 0; peer < ranks; ++peer)
        fields.push_back(slabs[peer].narrow(0, 1 + peer,
                                            int64_t{experts} * ranks * shapes[peer][0] * shapes[peer][1]));
      auto in_place_ep = field.narrow(0, start, ep.numel()).view_as(ep);
      auto in_place_tp = field.narrow(0, start, tp.numel()).view_as(tp);
      in_place_ep.copy_(ep);
      int waits = 0;
      auto wait = [&] { ++waits; barrier.arrive_and_wait(); };
      map.exchange_in_place(in_place_ep, true, fields, wait);
      const bool in_place_to_tp = in_place_tp.equal(tp);
      map.exchange_in_place(in_place_ep, false, fields, wait);
      const bool untouched = field.narrow(0, 0, start).eq(-9).all().item<bool>() &&
          field.narrow(0, start + std::max(ep.numel(), tp.numel()), 3).eq(-9).all().item<bool>();
      return exchanged && waits == 4 && in_place_to_tp && in_place_ep.equal(ep) && untouched;
    }));
    for (auto& worker: workers) TORCH_CHECK(worker.get(), "packed expert exchange disagrees with checkpoint tiles");
    }
  }
}
