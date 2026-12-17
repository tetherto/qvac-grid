#include "qvac_grid/layers/attention/gdn_attention_metadata.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <iostream>

using namespace qvac_grid;
namespace {
void exact(const at::Tensor& actual, const at::Tensor& expected) {
  if (!at::equal(actual, expected))
    throw std::runtime_error("masked all-layer state snapshot differs");
}
}
int main(int argc, char** argv) {
  try {
    if (argc != 3) throw std::invalid_argument("usage: mamba_track_states_smoke MANIFEST DEVICE");
    const at::Device device(at::kCUDA, std::stoi(argv[2]));
    c10::cuda::CUDAGuard guard(device);
    const auto& kernels = qwen_package_kernels(device.index(), argv[1]);
    for (const auto batch : {1, 8, 17}) for (const auto layers : {1, 3})
        for (const auto kda : {false, true}) {
      MambaStatePool pool(2 * batch + 1, device);
      KDAStateDescriptor d{129, 3, 2, 128, 128};
      if (kda) pool.reserve_kda_layers(layers, d);
      else pool.reserve_gdn_layers(layers, 129, 3, 2, 128, 128);
      for (int l = 0; l < layers; ++l) {
        if (kda) pool.register_kda_layer(d);
        else pool.register_gdn_layer(129, 3, 2, 128, 128);
      }
      const auto& conv = pool.packed_gdn_convolution();
      const auto& state = pool.packed_gdn_temporal();
      auto src = at::arange(1, batch + 1, conv.options().dtype(at::kInt));
      auto dst = at::arange(batch + 1, 2 * batch + 1, conv.options().dtype(at::kLong));
      auto mask = at::zeros({batch}, conv.options().dtype(at::kBool));
      // Compile before capture. Capturing an empty mask must still retain a
      // dynamic masked-copy node, usable at a later prefix-cache boundary.
      track_mamba_states_all_layers(kernels, pool, src, mask, dst, batch);
      c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
      auto stream = c10::cuda::getStreamFromPool(false, device.index());
      c10::cuda::CUDAStreamGuard scope(stream);
      at::cuda::CUDAGraph graph;
      graph.capture_begin();
      track_mamba_states_all_layers(kernels, pool, src, mask, dst, batch);
      graph.capture_end();
      for (int step = 0; step < 4; ++step) {
        conv.fill_(-11); state.fill_(-13); mask.zero_();
        auto expected_conv = conv.clone(), expected_state = state.clone();
        for (int row = 0; row < batch; ++row) {
          const int source = row + 1, target = batch + row + 1;
          for (int layer = 0; layer < layers; ++layer) {
            const float value = 1 + layer * batch + row + 100 * step;
            conv[layer][source].fill_(value); state[layer][source].fill_(value + 1);
            expected_conv[layer][source].fill_(value); expected_state[layer][source].fill_(value + 1);
            if (step != 3 && (row + step) % 2 == 0) {
              mask[row].fill_(true);
              expected_conv[layer][target].fill_(value); expected_state[layer][target].fill_(value + 1);
            }
          }
        }
        // Inactive padding may carry -1 source/destination; an empty mask
        // must leave every target intact, including after a tracked replay.
        if (step == 2) {
          mask.zero_(); src.fill_(-1); dst.fill_(-1);
        }
        if (step >= 2) {
          expected_conv.copy_(conv); expected_state.copy_(state);
        }
        graph.replay(); stream.synchronize();
        exact(conv, expected_conv); exact(state, expected_state);
      }
    }
    std::cout << "all-layer GDN/KDA masked snapshots and changing graph masks exact\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
