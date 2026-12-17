// Real CUDA stream/event/copy tests. Row-copy callbacks are test fixtures,
// not serving transfer kernels or a performance substitute for them.
#include "qvac_grid/managers/hicache_controller.h"
#include "qvac_grid/utils/json.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <chrono>
#include <iostream>
#include <sstream>
#include <thread>

using namespace qvac_grid;
using I = std::int64_t;
void check(bool value) { if (!value) throw std::runtime_error("HiCache CUDA check failed"); }
template<class F> void rejects(F&& fn) {
  bool rejected = false;
  try { fn(); } catch (const std::exception&) { rejected = true; }
  check(rejected);
}
HostIndices ids(std::initializer_list<I> values) { return std::make_shared<const std::vector<I>>(values); }
at::Tensor tensor(const std::vector<I>& values) { return at::tensor(values, at::TensorOptions().dtype(at::kLong)); }
std::vector<I> values(const at::Tensor& t) {
  auto cpu = t.to(at::kCPU).to(at::kLong).contiguous().reshape({-1});
  const auto* data = cpu.data_ptr<I>();
  return {data, data + cpu.numel()};
}
void emit(const std::vector<I>& data) {
  std::cout << '[';
  for (std::size_t i = 0; i < data.size(); ++i) std::cout << (i ? "," : "") << data[i];
  std::cout << ']';
}
std::string show(const at::Tensor& data) {
  std::string result;
  for (auto v : values(data)) result += (result.empty() ? "" : ",") + std::to_string(v);
  return result;
}

struct Fixture {
  std::shared_ptr<L2PoolBinding> binding;
  std::shared_ptr<HostKVCache> device_slots;
  at::Tensor host, device;
};
Fixture fixture(int layers, int width, int offset, int dcp,
                const std::shared_ptr<std::vector<std::string>>& log, const std::string& name) {
  constexpr int rows = 12;
  Fixture f;
  f.host = at::full({layers, rows, width}, -1, at::TensorOptions().dtype(at::kFloat).pinned_memory(true));
  f.device = (at::arange(layers * rows * width, at::TensorOptions().dtype(at::kFloat)) + offset)
      .reshape({layers, rows, width}).to(at::Device(at::kCUDA, 0));
  f.device_slots = std::make_shared<HostKVCache>(rows, 1);
  f.binding = std::make_shared<L2PoolBinding>();
  f.binding->host_pool = std::make_shared<HostKVCache>(rows, 1);
  f.binding->device = f.device.device(); f.binding->layer_num = layers;
  f.binding->dcp_size = dcp; f.binding->layout = "page_first_direct";
  f.binding->prepare_transfer_indices = [log, name, dcp](const auto& host, const auto& device, const auto&) {
    auto h = host.to(at::kCPU), d = device.to(at::kCPU);
    log->push_back(name + ":prepare:" + show(h) + ":" + show(d));
    return std::pair{h, at::floor_divide(d, dcp)};
  };
  f.binding->backup_from_device_all_layer_physical = [h=f.host, d=f.device, log, name](const auto& host, const auto& device, const auto&) {
    log->push_back(name + ":backup");
    auto hs = values(host), ds = values(device);
    for (std::size_t i = 0; i < hs.size(); ++i)
      for (I layer = 0; layer < h.size(0); ++layer)
        h[layer][hs[i]].copy_(d[layer][ds[i]], true);
  };
  f.binding->load_to_device_per_layer_physical = [h=f.host, d=f.device, log, name](const auto& host, const auto& device, int layer, const auto&, bool draft) {
    log->push_back(name + ":load:" + std::to_string(layer) + ":" + (draft ? "1" : "0"));
    auto hs = values(host), ds = values(device);
    for (std::size_t i = 0; i < hs.size(); ++i) d[layer][ds[i]].copy_(h[layer][hs[i]], true);
  };
  return f;
}

void replay(const json::Value& command) {
  const int layers = command.at("layers").integer(), width = command.at("width").integer();
  const int dcp = command.at("dcp").integer();
  const bool current = command.at("current").boolean();
  auto log = std::make_shared<std::vector<std::string>>();
  auto main = fixture(layers, width, 100, dcp, log, "kv");
  auto side = fixture(1, width + 1, 1000, dcp, log, "side");
  auto draft = fixture(1, width + 2, 2000, dcp, log, "draft");
  L2TransferEngine engine(command.at("backend").string(), 0);
  auto hi = tensor({4, 1, 6, 3});
  auto di = tensor({0 * dcp, 4 * dcp + dcp-1, 2 * dcp, 6 * dcp + dcp-1});
  auto translate = [](const at::Tensor& indices) { return 11 - indices; };
  auto transfers = std::vector<L2Transfer>{{main.binding, hi, di, {}, false, translate},
      {side.binding, hi, di, {}, false, translate}, {draft.binding, hi, di, {}, false, translate}};
  auto completion = engine.submit_device_to_host(transfers);
  completion.finish_event->synchronize();
  check(completion.timing_enabled);
  main.device.fill_(-2); side.device.fill_(-2); draft.device.fill_(-2);
  LayerDoneCounter counter(layers, [] { return make_cuda_cache_event(); });
  auto& events = counter.event(counter.update_producer());
  events.start_event()->record();
  transfers.back().layer_mapper = [layers](int layer) -> std::optional<int> {
    return layer == layers - 1 ? std::optional<int>(0) : std::nullopt;
  };
  transfers.back().is_draft = true;
  auto submit = [&] {
    return engine.submit_host_to_device(transfers, layers, events.start_event(), [&](int layer) {
      log->push_back("done:" + std::to_string(layer)); events.complete(layer);
    });
  };
  if (current) {
    auto scope = engine.on_current_stream();
    { auto nested = engine.on_current_stream(); completion = submit(); }
  } else completion = submit();
  counter.set_consumer(0);
  counter.wait_until(layers - 1);
  c10::cuda::getCurrentCUDAStream().synchronize();
  completion.finish_event->synchronize();
  engine.reap_completed();
  std::cout << "{\"host\":"; emit(values(main.host));
  std::cout << ",\"device\":"; emit(values(main.device));
  std::cout << ",\"side\":"; emit(values(side.device));
  std::cout << ",\"draft\":"; emit(values(draft.device));
  std::cout << ",\"trace\":[";
  for (std::size_t i=0; i<log->size(); ++i) std::cout << (i ? "," : "") << json::quote_string(log->at(i));
  std::cout << "]}\n";
}

void CUDART_CB delay(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(40)); }
std::shared_ptr<HiCacheDevicePool> controller_binding(const Fixture& f) {
  auto b = std::make_shared<HiCacheDevicePool>();
  b->transfer = f.binding;
  b->alloc = [pool=f.device_slots](I n) { return pool->alloc(n); };
  b->free = [pool=f.device_slots](HostIndices indices) { pool->free(std::move(indices)); };
  b->size_per_token = f.host.size(0) * f.host.size(2) * f.host.element_size();
  return b;
}

void smoke() {
  auto log = std::make_shared<std::vector<std::string>>();
  auto kv = fixture(3, 16, 100, 1, log, "kv");
  auto state = fixture(2, 7, 1000, 1, log, "state");
  auto kb = controller_binding(kv), sb = controller_binding(state);
  auto group = std::make_shared<HostPoolGroup>(std::vector<PoolEntry>{
      {"kv", kv.binding->host_pool, true, {}, kb}, {"mamba", state.binding->host_pool, false, {}, sb}});
  HybridCacheController controller(group, 3, "direct", 0);
  auto producer = c10::cuda::getStreamFromPool();
  controller.set_write_fence_stream(producer);
  {
    c10::cuda::CUDAStreamGuard guard(producer);
    C10_CUDA_CHECK(cudaLaunchHostFunc(producer.stream(), delay, nullptr));
    kv.device.fill_(37); state.device.fill_(91);
  }
  std::vector<PoolTransfer> backup{{"mamba", {}, ids({8}), {}}};
  backup[0].nodes_to_load = std::vector<std::uint64_t>{27};
  auto host_a = controller.write(ids({4, 6}), {}, 7, backup, false);
  check(backup[0].host_indices && backup[0].host_indices->size() == 1);
  check(*backup[0].nodes_to_load == std::vector<std::uint64_t>{27});
  auto host_b = controller.write(ids({1, 3}), {}, 8, {}, false);
  check(controller.ack_write_queue().empty());
  controller.start_writing();
  auto ack = controller.ack_write_queue().front();
  ack.finish_event->synchronize();
  check(ack.node_ids == std::vector<I>({7,8}));
  check(ack.num_tokens == 4 && ack.num_tokens_by_pool->at("mamba") == 1);
  check(ack.num_bytes == 4 * 3 * 16 * 4 + 2 * 7 * 4);
  check(kv.host[0][0][0].item<int>() == 37 && state.host[1][0][0].item<int>() == 91);

  // Reclaimed rows are still being written by overlap forward work. The
  // load fence must order the entire payload, including recurrent state.
  controller.set_load_fence_stream(producer);
  {
    c10::cuda::CUDAStreamGuard guard(producer);
    C10_CUDA_CHECK(cudaLaunchHostFunc(producer.stream(), delay, nullptr));
    kv.device.fill_(-7); state.device.fill_(-9);
  }
  std::vector<PoolTransfer> loads{{"mamba", backup[0].host_indices, {}, {}}};
  auto loaded = controller.load(host_a, {}, 9, loads);
  check(loads[0].device_indices && *loads[0].device_indices == std::vector<I>{0});
  check(loaded && controller.ack_load_queue().empty());
  auto p = controller.start_loading();
  controller.layer_done_counter().set_consumer(p);
  controller.layer_done_counter().wait_until(2);
  c10::cuda::getCurrentCUDAStream().synchronize();
  check(kv.device[2][loaded->front()][0].item<int>() == 37);
  check(state.device[1][0][0].item<int>() == 91);
  auto load_ack = controller.ack_load_queue().front(); load_ack.finish_event->synchronize();
  check(load_ack.num_bytes == 2 * 3 * 16 * 4 + 2 * 7 * 4);
  check(controller.start_loading() == -1);

  // A failed side allocation gives back newly reserved FULL rows but keeps
  // caller-owned destinations; no operation or acknowledgement is submitted.
  auto held = state.device_slots->alloc(11);
  auto before = kv.device_slots->available_size();
  std::vector<PoolTransfer> failed_load{{"mamba", backup[0].host_indices, {}, {}}};
  check(!controller.load(host_b, {}, 10, failed_load));
  check(!failed_load[0].device_indices);
  check(kv.device_slots->available_size() == before);
  check(!controller.load(host_b, {}, 11, failed_load, ids({9,10})));
  check(kv.device_slots->available_size() == before);
  state.device_slots->free(held);
  check(controller.start_loading() == -1);
  rejects([&] { controller.evict_host(host_a, false); });

  // Exhaustion of a side HOST pool rolls back the primary reservation.
  auto host_held = state.binding->host_pool->alloc(11);
  auto host_before = group->available_size();
  std::vector<PoolTransfer> failed_backup{{"mamba", {}, ids({7}), {}}};
  check(!controller.write(ids({7}), {}, 12, failed_backup));
  check(!failed_backup[0].host_indices);
  check(group->available_size() == host_before);
  state.binding->host_pool->free(host_held);

  // Submitted work retains callback captures/pools after callers drop them.
  L2TransferEngine engine("direct", 0);
  auto retained = fixture(1, 16, 3, 1, log, "retained");
  std::weak_ptr<const L2PoolBinding> weak = retained.binding;
  C10_CUDA_CHECK(cudaLaunchHostFunc(engine.device_to_host_stream().stream(), delay, nullptr));
  auto done = engine.submit_device_to_host({{retained.binding, tensor({0}), tensor({1}), {}, false, {}}});
  retained = {};
  check(!weak.expired());
  done.finish_event->synchronize(); engine.reap_completed(); check(weak.expired());

  // Partial copy failure must drain prior copies before releasing ownership.
  auto broken = fixture(1, 16, 9, 1, log, "broken");
  auto original = broken.binding->backup_from_device_all_layer_physical;
  broken.binding->backup_from_device_all_layer_physical = [original](const auto& h, const auto& d, const auto& b) {
    original(h,d,b); throw std::runtime_error("injected transfer failure");
  };
  rejects([&] { engine.submit_device_to_host({{broken.binding, tensor({0}), tensor({1}), {}, false, {}}}); });
  check(broken.host[0][0][0].item<int>() == 25);
  controller.reset();
  check(controller.ack_write_queue().empty() && controller.ack_load_queue().empty());
  std::cout << "HiCache CUDA streams, fences, grouping, rollback and ownership passed\n";
}

int main(int argc, char** argv) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
  try {
    c10::cuda::CUDAGuard guard(0);
    if (argc == 2 && std::string(argv[1]) == "--smoke") smoke();
    else { std::string line; while (std::getline(std::cin, line)) replay(json::parse(line)); }
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
