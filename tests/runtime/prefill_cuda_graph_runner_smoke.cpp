#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include "qvac_grid/model_executor/piecewise_cuda_graph.h"
#include "qvac_grid/model_executor/forward_batch.h"

#include <torch/torch.h>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace qvac_grid;
void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}
template <class Work> void rejects(Work work) {
  bool rejected = false;
  try { work(); } catch (const std::exception&) { rejected = true; }
  require(rejected, "invalid prefill graph state was accepted");
}

// Dense graph -> eager attention-like bridge -> dense graph. This uses the
// actual breakable backend, not a mock graph, on every requested device.
class TestModel final : public PrefillCudaGraphModel {
 public:
  explicit TestModel(std::vector<int> devices) : devices_(std::move(devices)) {
    auto pool = std::make_shared<PiecewiseGraphPool>();
    before_.set_pool(pool);
    after_.set_pool(pool);
  }
  void capture_prefill_shape(std::int64_t padded, std::int64_t live) override {
    require(get_is_capture_mode(), "startup lacks ModelCaptureMode");
    shapes.push_back(padded);
    live_shapes.push_back(live);
    if (fail_capture) throw std::runtime_error("injected capture failure");
    (void)run(padded, live, 1);
  }
  void finish_prefill_capture() override {
    require(!get_is_capture_mode(), "capture mode leaked into cleanup");
    ++cleanups;
    if (fail_cleanup) throw std::runtime_error("injected cleanup failure");
  }
  PiecewiseCudaGraph::Tensors run(std::int64_t padded, std::int64_t live, int value) {
    PiecewiseCudaGraph::Tensors inputs;
    for (int device : devices_) {
      auto input = at::zeros({padded, 3},
          at::TensorOptions().device(at::kCUDA, device).dtype(at::kFloat));
      input.narrow(0, 0, live).fill_(value);
      inputs.push_back(input);
    }
    auto bridge = before_.run(inputs, [&](const auto& in) {
      require(get_is_capture_mode(), "dense segment lacks capture mode");
      ++dense_calls;
      PiecewiseCudaGraph::Tensors out;
      for (const auto& x : in) out.push_back(x * 2);
      return out;
    });
    ++eager_calls;
    for (auto& x : bridge) x = x + 3;
    auto result = after_.run(bridge, [&](const auto& in) {
      require(get_is_capture_mode(), "dense segment lacks capture mode");
      ++dense_calls;
      PiecewiseCudaGraph::Tensors out;
      for (const auto& x : in) out.push_back(x * 5);
      return out;
    });
    for (std::size_t i = 0; i < inputs.size(); ++i)
      require(at::equal(result[i], (inputs[i] * 2 + 3) * 5),
              "breakable prefill differs from eager");
    return result;
  }
  std::vector<std::int64_t> shapes, live_shapes;
  int cleanups = 0, dense_calls = 0, eager_calls = 0;
  bool fail_capture = false, fail_cleanup = false;
 private:
  std::vector<int> devices_;
  PiecewiseCudaGraph before_, after_;
};
}  // namespace

int main(int argc, char** argv) {
  try {
    const int count = argc > 1 ? std::stoi(argv[1]) : 1;
    require(count > 0, "device count must be positive");
    if (torch::cuda::device_count() < static_cast<std::size_t>(count)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: prefill runner needs " << count << " GPUs\n";
      return 0;
    }
    std::vector<int> devices;
    for (int i = 0; i < count; ++i) devices.push_back(i);
    for (auto buckets : {std::vector<std::int64_t>{8, 4}, {4, 4}, {0, 8}})
      rejects([&] { PrefillCudaGraphRunner bad(buckets, devices, 10); });
    rejects([&] { PrefillCudaGraphRunner bad({4}, {}, 10); });
    rejects([&] { PrefillCudaGraphRunner bad({4}, {0, 0}, 10); });
    rejects([&] { PrefillCudaGraphRunner bad({4}, {-1}, 10); });
    rejects([&] { PrefillCudaGraphRunner bad({4}, devices, 0); });

    TestModel model(devices);
    PrefillCudaGraphRunner disabled({}, {}, 0);
    disabled.capture(model);
    require(disabled.ready() && disabled.padded_num_tokens(100) == 0 &&
            model.cleanups == 0 && model.shapes.empty(), "disabled path called the model");
    PrefillCudaGraphRunner runner({4, 8, 16}, devices, 10);
    rejects([&] { (void)runner.padded_num_tokens(4); });
    runner.capture(model);
    ForwardBatch batch;
    batch.forward_mode = ForwardMode::EXTEND;
    batch.input_ids = at::zeros({4}, at::kLong);
    batch.input_embeds = at::zeros({4, 3});
    require(!runner.can_run_graph(batch), "uncaptured embedding variant accepted");
    TestModel embedding_model(devices);
    PrefillCudaGraphRunner embedding_runner({4, 8, 16}, devices, 10, true);
    embedding_runner.capture(embedding_model);
    require(embedding_runner.can_run_graph(batch), "captured embedding variant ran eager");
    batch.replace_embeds = at::zeros({4, 3});
    require(!embedding_runner.can_run_graph(batch), "unsupported replacement embeddings accepted");
    require(runner.ready() && model.cleanups == 1 &&
            model.shapes == std::vector<std::int64_t>({16, 8, 4}) &&
            model.live_shapes == std::vector<std::int64_t>({10, 8, 4}) &&
            runner.captured_num_tokens() == model.shapes,
            "capture order, capacity or cleanup changed");
    rejects([&] { runner.capture(model); });
    require(runner.padded_num_tokens(0) == 0 && runner.padded_num_tokens(1) == 0 &&
            runner.padded_num_tokens(2) == 4 && runner.padded_num_tokens(5) == 8 &&
            runner.padded_num_tokens(9) == 16 && runner.padded_num_tokens(16) == 16 &&
            runner.padded_num_tokens(17) == 0, "upstream padding policy changed");
    // The post-capture memory probe releases eager warmup cache.
    // Captured weak views must remain valid because the graphs pin the pool.
    c10::cuda::CUDACachingAllocator::emptyCache();
    const int dense_calls = model.dense_calls, eager_calls = model.eager_calls;
    auto retained = model.run(8, 7, 11);
    PiecewiseCudaGraph::Tensors saved;
    for (const auto& x : retained) saved.push_back(x.clone());
    for (int repeat = 0; repeat < 24; ++repeat) {
      const int live = 2 + repeat % 15;
      (void)model.run(runner.padded_num_tokens(live), live, repeat);
      for (std::size_t i = 0; i < saved.size(); ++i)
        require(at::equal(saved[i], retained[i]), "replay overwrote retained eager output");
    }
    require(model.dense_calls == dense_calls && model.eager_calls == eager_calls + 25,
            "replay recaptured dense work or skipped an eager bridge");
    for (bool cleanup_failure : {false, true}) {
      TestModel failing(devices);
      failing.fail_capture = !cleanup_failure;
      failing.fail_cleanup = cleanup_failure;
      PrefillCudaGraphRunner failed({4}, devices, 4);
      rejects([&] { failed.capture(failing); });
      require(!failed.ready() && failed.captured_num_tokens().empty() &&
              failing.cleanups == 1, "failed capture published state or repeated cleanup");
      rejects([&] { failed.capture(failing); });
      rejects([&] { (void)failed.padded_num_tokens(4); });
    }
    require(!get_is_capture_mode(), "capture mode leaked after failure");
    std::cout << "shared_prefill_runner=pass\ndevices=" << count
              << "\nsegmented_replay_padding_lifecycle=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
