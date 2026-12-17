#include "qvac_grid/mem_cache/paged_attention_kv_pool.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/mem_cache/dsa_kv_pool.h"
#include "qvac_grid/model_executor/breakable_cuda_graph.h"
#include "qvac_grid/mem_cache/l2_transfer.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <chrono>
#include <iostream>
#include <thread>

using namespace qvac_grid;
namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}
struct Event : CacheEvent {
  int id;
  std::vector<int>& waits;
  Event(int id, std::vector<int>& waits) : id(id), waits(waits) {}
  void record() override {}
  void wait() override { waits.push_back(id); }
  bool query() override { return true; }
  void synchronize() override {}
};
void cpu() {
  std::vector<int> waits;
  int id = 0;
  LayerDoneCounter counter(6, [&] { return std::make_shared<Event>(id++, waits); });
  PagedAttentionKvPool kv(2, 16, 4, 4, 2, at::kCPU, at::kFloat);
  kv.register_mha_layer(1); kv.register_mha_layer(1);
  MambaStatePool state(2, at::kCPU);
  state.register_gdn_layer(2, 2, 1, 2, 2, at::kFloat);
  state.register_ple_layer(2, 2, 0, at::kFloat);
  kv.register_layer_transfer_counter(&counter, {1, 5});
  state.register_layer_transfer_counter(&counter, {2}, {4});
  DsaKvPoolDescriptor desc;
  desc.size = 256; desc.page_size = 128; desc.kv_lora_rank = 16;
  desc.index_head_dim = 128; desc.index_kpool = 2; desc.index_kpool_compress = true;
  desc.max_running_requests = 2; desc.layer_ids = {7, 11};
  DSATokenToKVPool dsa(desc, at::kCPU);
  dsa.register_layer_transfer_counter(&counter, {0, 3});
  const auto locations = at::tensor({1}, at::kLong);
  for (int round = 0; round < 96; ++round) {
    int consumer = round % 4 - 1;
    counter.set_consumer(consumer);
    waits.clear();
    (void)kv.raw_key_cache(0); (void)kv.raw_value_cache(1);
    (void)state.packed_gdn_temporal();
    (void)dsa.raw_key_buffer(7); (void)dsa.raw_index_k_with_scale_buffer(11);
    // Compression tails are request-side state, not KV accessors.
    (void)dsa.compress_tail_k(7); (void)dsa.compress_tail_score(11);
    require(waits.empty(), "raw payload descriptor waited on its own load");
    (void)kv.key_cache(0); (void)kv.value_cache(1);
    (void)kv.gather_key(1, locations); (void)kv.gather_value(0, locations);
    (void)state.gdn_convolution_state(0); (void)state.gdn_temporal_state(0);
    (void)state.ple_convolution_state(0);
    (void)dsa.get_key_buffer(11); (void)dsa.get_index_k_with_scale_buffer(7);
    (void)dsa.index_key_view(11); (void)dsa.index_scale_view(7);
    std::vector<int> expected;
    if (consumer >= 0)
      for (int layer : {1, 5, 5, 1, 2, 2, 4, 3, 0, 3, 0}) expected.push_back(consumer * 7 + layer);
    require(waits == expected, "pool lost hybrid layer route or selected consumer");
    waits.clear();
    state.copy_slot(1, 2);
    expected.clear();
    if (consumer >= 0)
      for (int layer : {2, 4}) expected.push_back(consumer * 7 + layer);
    require(waits == expected, "recurrent COW bypassed source layer readiness");
    waits.clear();
    wait_for_layer_loads(dsa.layer_transfer_binding());
    expected.clear();
    if (consumer >= 0)
      for (int layer = 0; layer < 6; ++layer) expected.push_back(consumer * 7 + layer);
    require(waits == expected, "fallback did not resolve all layers exactly once");
  }
  bool rejected = false;
  try { state.register_layer_transfer_counter(&counter, {0}, {6}); }
  catch (const std::invalid_argument&) { rejected = true; }
  require(rejected, "invalid side route accepted");
  counter.set_consumer(0); waits.clear();
  (void)state.gdn_temporal_state(0);
  require(waits == std::vector<int>{2}, "failed route registration changed live state binding");
  LayerTransferBinding part;
  part.bind(&counter, {4, 1, 3}, 3);
  waits.clear(); part.wait_for_part();
  require(waits == std::vector<int>{4}, "part wait did not fence the last transfer layer");
  part.bind(&counter, {}, 0);
  waits.clear(); part.wait_for_part();
  require(waits.empty(), "empty part waited on an unrelated layer");
  kv.register_layer_transfer_counter(nullptr, {});
  state.register_layer_transfer_counter(nullptr, {});
  waits.clear(); (void)kv.key_cache(1); (void)state.gdn_temporal_state(0);
  require(waits.empty(), "detached pool still waits");
  dsa.register_layer_transfer_counter(nullptr, {});
  (void)dsa.get_key_buffer(7); (void)dsa.index_scale_view(11);
  wait_for_layer_loads(dsa.layer_transfer_binding());
  require(waits.empty(), "detached DSA pool still waits");
  std::cout << "96 pool layer/slot route cycles pass\n";
}

void CUDART_CB delay(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(4)); }

void gpu() {
  const c10::cuda::CUDAGuard guard(0);
  LayerDoneCounter counter(4, [] { return make_cuda_cache_event(); });
  MambaStatePool state(2, at::Device(at::kCUDA, 0));
  KDAStateDescriptor descriptor{2, 2, 1, 2, 2, at::kFloat, at::kFloat};
  state.reserve_kda_layers(2, descriptor);
  state.register_kda_layer(descriptor); state.register_kda_layer(descriptor);
  // Capture raw payload references before installing waits, as the assembler does.
  const at::Tensor conv = state.kda_convolution_state(0).select(0, 1);
  const at::Tensor temporal = state.kda_temporal_state(1).select(0, 1);
  auto events = std::make_shared<HiCacheGraphEvents>(state.layer_transfer_binding(), 0, std::vector<int>{1, 3});
  BreakableCudaGraph graph({0});
  graph.register_hicache_graph_events(events);
  auto input = at::ones({1}, at::TensorOptions().device(at::kCUDA).dtype(at::kFloat));
  auto work = [&](const BreakableCudaGraph::Tensors& x) {
    // Production static prefill reads pool views directly. The accessors
    // must capture dependencies without a separate backend/test hook.
    auto a = x[0] + state.kda_convolution_state(0).select(0, 1).sum();
    auto bridge = BreakableCudaGraph::eager({a}, [](const auto& y) {
      return BreakableCudaGraph::Tensors{y[0] * 2};
    });
    return BreakableCudaGraph::Tensors{
      bridge[0] + state.kda_temporal_state(1).select(0, 1).sum()};
  };
  (void)graph.run({input}, work);  // no-load capture, completed placeholders
  C10_CUDA_CHECK(cudaDeviceSynchronize());
  state.register_layer_transfer_counter(&counter, {1, 3});
  const auto copy_stream = c10::cuda::getStreamFromPool(false, 0);
  const auto host_options = at::TensorOptions().device(at::kCPU).dtype(at::kFloat).pinned_memory(true);
  auto host_conv = at::zeros(conv.sizes(), host_options);
  auto host_temporal = at::zeros(temporal.sizes(), host_options);
  for (int round = 1; round <= 96; ++round) {
    const int slot = counter.update_producer();
    host_conv.fill_(round); host_temporal.fill_(round + 1);
    {
      const c10::cuda::CUDAStreamGuard copy_guard(copy_stream);
      C10_CUDA_CHECK(cudaLaunchHostFunc(copy_stream.stream(), delay, nullptr));
      counter.event(slot).complete(0);
      conv.copy_(host_conv, true);
      counter.event(slot).complete(1);
      C10_CUDA_CHECK(cudaLaunchHostFunc(copy_stream.stream(), delay, nullptr));
      counter.event(slot).complete(2);
      temporal.copy_(host_temporal, true);
      counter.event(slot).complete(3);
    }
    counter.set_consumer(slot);
    auto result = graph.run({input}, work, {}, false);
    const float expected = 2 * (1 + conv.numel() * round) + temporal.numel() * (round + 1);
    require(result[0].item<float>() == expected, "graph read stale state after load-slot rotation");
    counter.set_consumer(-1);
    require(graph.run({input}, work, {}, false)[0].item<float>() == expected,
            "no-load replay did not restore ready events");
  }
  require(graph.replays() == 193, "unexpected graph replay count");
  // A second request can hit the just-materialized device checkpoint while
  // the first request's H2D is in flight. COW must fence the source itself;
  // waiting only when attention reads the destination is too late.
  for (int round = 1; round <= 24; ++round) {
    const int slot = counter.update_producer();
    host_conv.fill_(round + 100); host_temporal.fill_(round + 200);
    {
      const c10::cuda::CUDAStreamGuard copy_guard(copy_stream);
      C10_CUDA_CHECK(cudaLaunchHostFunc(copy_stream.stream(), delay, nullptr));
      conv.copy_(host_conv, true);
      counter.event(slot).complete(0); counter.event(slot).complete(1);
      C10_CUDA_CHECK(cudaLaunchHostFunc(copy_stream.stream(), delay, nullptr));
      temporal.copy_(host_temporal, true);
      counter.event(slot).complete(2); counter.event(slot).complete(3);
    }
    counter.set_consumer(slot);
    state.copy_slot(1, 2);
    require(state.kda_convolution_state(0)[2].eq(round + 100).all().item<bool>() &&
            state.kda_temporal_state(1)[2].eq(round + 200).all().item<bool>(),
            "recurrent COW copied a checkpoint before H2D completed");
    counter.set_consumer(-1);
  }
  // Without live event nodes, cached tensor views inside the graph bypass pool
  // accessors. All layer dependencies are resolved before the first replay.
  BreakableCudaGraph fallback({0});
  fallback.register_hicache_pool(&state.layer_transfer_binding());
  auto cached_work = [&](const BreakableCudaGraph::Tensors& x) {
    auto a = x[0] + conv.sum();
    auto bridge = BreakableCudaGraph::eager({a}, [](const auto& y) {
      return BreakableCudaGraph::Tensors{y[0] * 2};
    });
    return BreakableCudaGraph::Tensors{bridge[0] + temporal.sum()};
  };
  (void)fallback.run({input}, cached_work);
  for (int round = 1; round <= 24; ++round) {
    const int slot = counter.update_producer();
    host_conv.fill_(-round); host_temporal.fill_(round);
    {
      const c10::cuda::CUDAStreamGuard copy_guard(copy_stream);
      C10_CUDA_CHECK(cudaLaunchHostFunc(copy_stream.stream(), delay, nullptr));
      conv.copy_(host_conv, true);
      counter.event(slot).complete(0); counter.event(slot).complete(1);
      C10_CUDA_CHECK(cudaLaunchHostFunc(copy_stream.stream(), delay, nullptr));
      temporal.copy_(host_temporal, true);
      counter.event(slot).complete(2); counter.event(slot).complete(3);
    }
    counter.set_consumer(slot);
    const float expected = 2 * (1 - conv.numel() * round) + temporal.numel() * round;
    require(fallback.run({input}, cached_work, {}, false)[0].item<float>() == expected,
            "fallback graph read cached views before H2D");
    counter.set_consumer(-1);
    require(fallback.run({input}, cached_work, {}, false)[0].item<float>() == expected,
            "fallback no-load replay changed cached views");
  }
  // The alternate CPU-future counter runs each layer callback once before the
  // entire graph, not once per breakable segment.
  std::vector<int> waits;
  int id = 0;
  LayerDoneCounter futures(4, [&] { return std::make_shared<Event>(id++, waits); });
  MambaStatePool future_state(2, at::Device(at::kCUDA, 0));
  future_state.reserve_kda_layers(2, descriptor);
  future_state.register_kda_layer(descriptor); future_state.register_kda_layer(descriptor);
  future_state.kda_convolution_state(0).zero_();
  future_state.kda_temporal_state(1).zero_();
  const auto& future_pool = future_state.layer_transfer_binding();
  auto future_events = std::make_shared<HiCacheGraphEvents>(future_pool, 0, std::vector<int>{1, 3});
  BreakableCudaGraph future_graph({0});
  future_graph.register_hicache_graph_events(future_events);
  auto future_work = [&](const BreakableCudaGraph::Tensors& x) {
    auto a = x[0] + 1 + future_state.kda_convolution_state(0).sum();
    auto bridge = BreakableCudaGraph::eager({a}, [](const auto& y) {
      return BreakableCudaGraph::Tensors{y[0] * 2};
    });
    return BreakableCudaGraph::Tensors{bridge[0] + 1 + future_state.kda_temporal_state(1).sum()};
  };
  (void)future_graph.run({input}, future_work);
  future_state.register_layer_transfer_counter(&futures, {1, 3});
  BreakableCudaGraph future_fallback({0});
  future_fallback.register_hicache_pool(&future_pool);
  (void)future_fallback.run({input}, future_work);
  for (int slot : {0, 1, 2, -1}) {
    waits.clear(); futures.set_consumer(slot);
    require(future_graph.run({input}, future_work, {}, false)[0].item<float>() == 5,
            "CPU-future graph replay changed output");
    std::vector<int> expected;
    if (slot >= 0) for (int layer = 0; layer < 4; ++layer) expected.push_back(slot * 5 + layer);
    require(waits == expected, "CPU-future layer callbacks repeated across segments");
    waits.clear();
    require(future_fallback.run({input}, future_work, {}, false)[0].item<float>() == 5,
            "fallback CPU-future graph changed output");
    require(waits == expected, "fallback CPU-future callbacks did not run exactly once");
  }
  std::cout << "120 delayed DMA/slot rotation cycles, 242 breakable replays pass\n";
}
}
int main(int argc, char**) {
  try {
    if (argc > 1) {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "QVAC_GRID_TEST_SKIPPED: HiCache graph waits need CUDA\n";
        return 77;
      }
      gpu();
    } else cpu();
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
