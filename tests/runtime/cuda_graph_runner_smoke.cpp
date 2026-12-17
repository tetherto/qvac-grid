#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/layers/attention/attention_backend.h"
#include "qvac_grid/model_executor/forward_context.h"

#include <torch/torch.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace qvac_grid;

void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class Work>
void rejects(Work work) {
  bool rejected = false;
  try { work(); } catch (const std::exception&) { rejected = true; }
  require(rejected, "invalid graph plan was not rejected");
}

// A non-model-specific adapter with one static buffer on each rank. No
// checkpoint or kernels beyond ATen are needed to exercise shared ownership.
class TestModel : public CudaGraphModel {
 public:
  static inline int finish_count = 0;
  TestModel(DecodeGraphKey key, const std::vector<int>& devices,
            std::vector<int>& calls)
      : key_(key), calls_(calls) {
    for (int device : devices)
      inputs_.push_back(at::zeros({key.batch_size * key.token_width, 3},
          at::TensorOptions().device(at::Device(at::kCUDA, device)).dtype(at::kFloat)));
  }

  at::Tensor prepare_replay(ForwardBatch& batch) override {
    stage(batch);
    return batch.input_ids.clone();  // staging lifetime across capture
  }
  void prepare_capture() override {
    for (auto& input : inputs_) input.zero_();
  }
  void restore_replay(ForwardBatch& batch, const at::Tensor& staging) override {
    require(at::equal(staging, batch.input_ids), "capture changed staging input");
    stage(batch);
  }
  at::Tensor forward() override {
    require(get_is_capture_mode(), "warmup/forward lacks ModelCaptureMode");
    require(in_capture_context_, "model capture context was not entered");
    ++calls_.at(static_cast<std::size_t>(key_.batch_size));
    at::Tensor root;
    for (auto& input : inputs_) {
      auto output = input * 2 + static_cast<float>(key_.layer_range);
      if (!root.defined()) root = output;
    }
    hidden_ = root + 7;
    return root;
  }
  at::Tensor hidden_states() const override { return hidden_; }
  void finish_replay(ForwardBatch&) override {
    require(!get_is_capture_mode(), "replay output hook ran during capture");
    // Read the graph-written buffers on this stream. This also checks ordering
    // on changed inputs and padded batches without an extra host synchronize.
    ++finish_count;
    for (auto& input : inputs_) input.add_(1);
  }
  void with_capture_context(const std::function<void()>& capture) override {
    require(get_is_capture_mode(), "backend capture scope lacks ModelCaptureMode");
    in_capture_context_ = true;
    try {
      capture();
    } catch (...) {
      in_capture_context_ = false;
      throw;
    }
    in_capture_context_ = false;
  }
 private:
  at::Tensor hidden_;
  void stage(ForwardBatch& batch) {
    for (auto& input : inputs_) {
      input.zero_();
      const auto rows = batch.batch_size * key_.token_width;
      input.narrow(0, 0, rows)
          .copy_(batch.input_ids.reshape({rows, 1}).expand({rows, 3}));
    }
  }
  DecodeGraphKey key_;
  std::vector<int>& calls_;
  std::vector<at::Tensor> inputs_;
  bool in_capture_context_ = false;
};

class DpTestModel final : public TestModel {
 public:
  DpTestModel(DecodeGraphKey key, const std::vector<int>& devices, std::vector<int>& calls)
      : TestModel(key, devices, calls) {
    batch_.batch_size = key.batch_size;
    batch_.input_ids = at::zeros({key.batch_size}, at::TensorOptions().device(at::kCUDA));
  }
  ForwardBatch* attention_capture_batch() override { return &batch_; }
  at::Tensor forward() override {
    require(batch_.global_num_tokens_cpu && *batch_.global_num_tokens_cpu ==
                std::vector<std::int64_t>({batch_.batch_size, batch_.batch_size}) &&
            batch_.global_dp_buffer_len == 2 * batch_.batch_size &&
            batch_.dp_padding_mode == DpPaddingMode::MAX_LEN &&
            batch_.dp_local_start_pos.defined() && batch_.dp_local_num_tokens.defined(),
            "DP graph lost its static gather geometry");
    return TestModel::forward();
  }
 private:
  ForwardBatch batch_;
};

class BackendWarmupModel final : public TestModel {
 public:
  BackendWarmupModel(DecodeGraphKey key, const std::vector<int>& devices,
                    std::vector<int>& calls, std::vector<int>& phases, int& fail_cleanup)
      : TestModel(key, devices, calls), phases_(phases),
        fail_cleanup_(fail_cleanup) {}
  void capture_barrier() override {
    require(get_is_capture_mode(), "warmup barrier lacks capture context");
    require(phases_.empty() || phases_.back() == 2,
            "barrier ran before prior cleanup");
    phases_.push_back(0);
  }
  void after_warmup() override {
    require(get_is_capture_mode(), "after-warmup hook lacks capture context");
    phases_.push_back(2);
    if (forwards_ == fail_cleanup_)
      throw std::runtime_error("injected backend cleanup failure");
  }
  at::Tensor forward() override {
    require(!phases_.empty() && phases_.back() == (forwards_ < 2 ? 0 : 2),
            "forward ran before its warmup barrier or cleanup");
    ++forwards_;
    phases_.push_back(forwards_ <= 2 ? 1 : 3);
    return TestModel::forward();
  }
 private:
  std::vector<int>& phases_;
  int& fail_cleanup_;
  int forwards_ = 0;
};

// Out-of-graph work must run each replay; in-graph work must be recorded
// once and replayed by CUDA, with no additional host model invocation.
class MetadataBackend final : public AttentionBackend {
 public:
  MetadataBackend(std::vector<std::string>& trace, int device) : trace(trace) {
    offset = at::zeros({1}, at::TensorOptions().device(at::Device(at::kCUDA, device)));
  }
  void init_forward_metadata_out_graph(ForwardBatch& batch, bool capture) override {
    require(batch.batch_size == 2, "metadata must use padded bucket batch");
    require(&get_attn_backend() == this, "metadata hook lacks backend context");
    trace.push_back(capture ? "capture-out" : "replay-out");
    offset.zero_();
  }
  void init_forward_metadata_in_graph(ForwardBatch&) override {
    require(&get_attn_backend() == this, "in-graph hook lacks backend context");
    trace.push_back("in");
    offset.add_(1);
  }
  void on_after_cuda_graph_warmup() override {
    trace.push_back("cleanup");
    offset.zero_();
  }
  std::vector<std::string>& trace;
  at::Tensor offset;
};
class MetadataModel final : public TestModel {
 public:
  MetadataModel(DecodeGraphKey key, const std::vector<int>& devices,
                std::vector<int>& calls, std::vector<std::string>& trace)
      : TestModel(key, devices, calls), backend(trace, devices.front()) {
    metadata.forward_mode = ForwardMode::DECODE;
    metadata.batch_size = key.batch_size;
  }
  AttentionBackend* attention_backend() override { return &backend; }
  ForwardBatch* attention_capture_batch() override { return &metadata; }
  ForwardBatch& attention_replay_batch(ForwardBatch& live) override {
    require(&live != &metadata, "live and static batch must differ");
    return metadata;
  }
  at::Tensor forward() override { return TestModel::forward() + backend.offset; }
 private:
  MetadataBackend backend;
  ForwardBatch metadata;
};

ForwardBatch batch(std::int64_t rows) {
  ForwardBatch result;
  result.forward_mode = ForwardMode::DECODE;
  result.batch_size = rows;
  result.input_ids = at::arange(1, rows + 1,
      at::TensorOptions().device(at::Device(at::kCUDA, 0)).dtype(at::kFloat));
  result.can_run_decode_cuda_graph = true;
  result.decode_cuda_graph_bucket_size = 4;
  return result;
}

void exact(const at::Tensor& output, const ForwardBatch& b) {
  const auto expected =
      (b.input_ids * 2 + static_cast<float>(b.split_index))
          .reshape({b.batch_size, 1}).expand({b.batch_size, 3});
  require(at::equal(output, expected), "graph differs from eager ATen");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const int count = argc > 1 ? std::stoi(argv[1]) : 1;
    require(count > 0, "device count must be positive");
    if (torch::cuda::device_count() < static_cast<std::size_t>(count)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA graph runner needs "
                << count << " GPUs\n";
      return 0;
    }
    std::vector<int> devices;
    for (int i = 0; i < count; ++i) devices.push_back(i);
    std::vector<int> calls(5);
    auto factory = [&](const DecodeGraphKey& key, c10::MempoolId_t pool) {
      return std::make_unique<CudaGraphBucket>(
          key, devices, pool, std::make_unique<TestModel>(key, devices, calls));
    };
    const auto pool = at::cuda::graph_pool_handle();
    rejects([&] { CudaGraphRunner bad({4, 1}, pool, factory, devices); });
    rejects([&] { CudaGraphRunner bad({1, 1}, pool, factory, devices); });
    rejects([&] { CudaGraphRunner bad({0, 1}, pool, factory, devices); });
    // Under DP attention a uniform TARGET_VERIFY runner is accepted as a
    // DECODE one is (DP speculation replays the largest shard's bucket).
    { CudaGraphRunner dp_verify({1}, pool, factory, devices,
                                ForwardMode::TARGET_VERIFY, 3, true); }
    // A uniform draft uses TARGET_VERIFY and returns one hidden row per
    // token. Exercise padded replay and changed inputs through the same owner.
    {
      CudaGraphRunner uniform({1, 2, 4}, at::cuda::graph_pool_handle(), factory,
          devices, ForwardMode::TARGET_VERIFY, 3);
      uniform.capture({ForwardMode::TARGET_VERIFY, 3, 4, 0});
      rejects([&] { uniform.capture({ForwardMode::DECODE, 1, 1, 0}); });
      auto live = batch(3);
      live.forward_mode = ForwardMode::TARGET_VERIFY;
      live.decode_cuda_graph_token_width = 3;
      live.input_ids = at::arange(9, live.input_ids.options());
      require(uniform.can_run_graph(live), "uniform draft bucket not admitted");
      for (const auto rows : {3, 1, 4, 2}) {
        live.batch_size = rows;
        live.input_ids = at::arange(rows * 3, live.input_ids.options()) + rows;
        const auto output = uniform.execute_prepared(live);
        const auto out = output.logits_output.next_token_logits;
        require(at::equal(out, (live.input_ids * 2).view({rows * 3, 1}).expand({rows * 3, 3})),
                "uniform draft output slice or input padding differs");
        require(output.can_run_graph && output.state_updated &&
            at::equal(output.logits_output.hidden_states, out + 7),
            "uniform auxiliary output is stale or incorrectly sliced");
      }
      live.decode_cuda_graph_token_width = 1;
      require(!uniform.can_run_graph(live), "uniform runner admitted wrong width");
      rejects([&] { uniform.execute_unplanned(live); });
      uniform.synchronize();
    }
    calls.assign(5, 0);
    TestModel::finish_count = 0;
    CudaGraphRunner runner({1, 2, 4}, pool, factory, devices);
    require(runner.pad_batch_size(3) == 4 && runner.pad_batch_size(5) == 0,
            "bucket padding changed");
    auto b = batch(3);
    exact(runner.execute(b), b);
    require(TestModel::finish_count == 1, "replay output hook did not run once");
    require(calls[4] == 3, "expected two warmups and one capture");
    auto state = runner.state();
    require(state.capture_count == 1 && state.replay_count == 1 &&
            state.generation == 1 && state.captured_graphs.size() == 1 &&
            runner.node_count(state.captured_graphs.front()) > 0,
            "capture state is wrong");
    rejects([&] { runner.execute(b); });  // stale generation
    b.decode_cuda_graph_generation = state.generation;
    rejects([&] { runner.execute(b); });  // duplicate capture
    b.decode_cuda_graph_captured = true;
    b.input_ids.add_(10);
    exact(runner.execute(b), b);
    require(calls[4] == 3, "replay called model forward on CPU");
    require(TestModel::finish_count == 2, "replay output hook did not run after changed inputs");
    // Different layer ranges must not collide.
    b.split_index = 1;
    rejects([&] { runner.execute(b); });  // unknown replay key
    b.decode_cuda_graph_captured = false;
    exact(runner.execute(b), b);
    state = runner.state();
    require(state.captured_graphs.size() == 2 && state.capture_count == 2,
            "shape key ignored the layer range");
    b.decode_cuda_graph_generation = state.generation;
    b.decode_cuda_graph_token_width = 2;
    rejects([&] { runner.execute(b); });
    b.decode_cuda_graph_token_width = 1;
    b.forward_mode = ForwardMode::EXTEND;
    rejects([&] { runner.execute_unplanned(b); });
    b = batch(5);
    rejects([&] { runner.execute_unplanned(b); });
    runner.invalidate();
    state = runner.state();
    require(state.captured_graphs.empty() && state.generation == 3 &&
            state.capture_count == 2 && state.replay_count == 3,
            "invalidation changed cumulative counters or retained a graph");
    // Startup order and overlap buckets share a pool but not scheduler state.
    CudaGraphRunner local({1, 2, 4}, pool, factory, devices);
    for (int rows : {4, 2, 1, 3, 1, 4}) {
      auto step = batch(rows);
      exact(local.execute_unplanned(step), step);
    }
    require(local.state().capture_count == 3 && local.state().replay_count == 6 &&
            runner.state().generation == 3, "independent runner state leaked");
    auto recapture = batch(2);
    recapture.decode_cuda_graph_bucket_size = 2;
    recapture.decode_cuda_graph_generation = runner.state().generation;
    exact(runner.execute(recapture), recapture);
    require(runner.state().capture_count == 3 && runner.state().generation == 4,
            "recapture after invalidation failed");
    // A failed factory must never publish a captured key.
    CudaGraphRunner failing({1}, pool,
        [](const DecodeGraphKey&, c10::MempoolId_t) -> std::unique_ptr<CudaGraphBucket> {
          throw std::runtime_error("injected adapter failure");
        }, devices);
    auto one = batch(1);
    rejects([&] { failing.execute_unplanned(one); });
    require(failing.state().captured_graphs.empty() &&
            failing.state().generation == 0, "failed capture was published");
    require(!get_is_capture_mode(), "capture mode leaked");
    // Qwen3.5-style startup capture must not replay a request or require
    // staging inputs. The first live replay uses the already captured graph.
    CudaGraphRunner startup({1, 2, 4}, at::cuda::graph_pool_handle(), factory, devices);
    for (int rows : {4, 2, 1})
      startup.capture({ForwardMode::DECODE, 1, rows, 0});
    require(startup.state().capture_count == 3 && startup.state().replay_count == 0,
            "startup capture unexpectedly replayed a request");
    rejects([&] { startup.capture({ForwardMode::DECODE, 1, 4, 0}); });
    rejects([&] { startup.capture({ForwardMode::DECODE, 1, 3, 0}); });
    rejects([&] { startup.capture({ForwardMode::EXTEND, 1, 1, 0}); });
    rejects([&] { startup.capture({ForwardMode::DECODE, 2, 1, 0}); });
    for (int rows : {1, 3, 2, 4}) {
      auto step = batch(rows);
      exact(startup.execute_unplanned(step), step);
    }
    require(startup.state().capture_count == 3 && startup.state().replay_count == 4,
            "startup replay recaptured an existing bucket");
    startup.invalidate();
    startup.capture({ForwardMode::DECODE, 1, 2, 0});
    auto startup_step = batch(2);
    exact(startup.execute_unplanned(startup_step), startup_step);
    rejects([&] { failing.capture({ForwardMode::DECODE, 1, 1, 0}); });
    require(failing.state().captured_graphs.empty() &&
            failing.state().capture_count == 0, "failed startup capture was published");
    {
      std::vector<std::string> trace;
      CudaGraphRunner metadata_runner({2}, at::cuda::graph_pool_handle(),
          [&](const DecodeGraphKey& key, c10::MempoolId_t shared_pool) {
            return std::make_unique<CudaGraphBucket>(key, devices, shared_pool,
                std::make_unique<MetadataModel>(key, devices, calls, trace));
          }, devices);
      metadata_runner.capture({ForwardMode::DECODE, 1, 2, 0});
      require(trace == std::vector<std::string>({"capture-out", "in", "cleanup",
                  "in", "cleanup", "in"}), "metadata capture hook order");
      for (int step = 0; step < 2; ++step) {
        auto input = batch(step + 1);
        exact(metadata_runner.execute_unplanned(input) - 1, input);
      }
      require(trace.size() == 8 && trace[6] == "replay-out" && trace[7] == "replay-out",
              "replay invoked host in-graph work or skipped out-of-graph prep");
      require(!has_forward_context(), "graph metadata leaked backend context");
    }
    std::vector<int> phases;
    int fail_cleanup = 1;
    CudaGraphRunner backend({1, 2, 4}, at::cuda::graph_pool_handle(),
        [&](const DecodeGraphKey& key, c10::MempoolId_t shared_pool) {
          return std::make_unique<CudaGraphBucket>(key, devices, shared_pool,
              std::make_unique<BackendWarmupModel>(
                  key, devices, calls, phases, fail_cleanup));
        }, devices);
    auto backend_batch = batch(2);
    rejects([&] { backend.execute_unplanned(backend_batch); });
    require(phases == std::vector<int>({0, 1, 2}) &&
            backend.state().captured_graphs.empty() &&
            backend.state().capture_count == 0 && !get_is_capture_mode(),
            "backend cleanup failure published a graph or leaked capture mode");
    fail_cleanup = 2;
    phases.clear();
    rejects([&] { backend.execute_unplanned(backend_batch); });
    require(phases == std::vector<int>({0, 1, 2, 0, 1, 2}) &&
            backend.state().captured_graphs.empty() &&
            backend.state().capture_count == 0 && !get_is_capture_mode(),
            "second cleanup failure published a graph or leaked capture mode");
    fail_cleanup = 0;
    phases.clear();
    exact(backend.execute_unplanned(backend_batch), backend_batch);
    require(phases == std::vector<int>({0, 1, 2, 0, 1, 2, 3}),
            "backend warmup/cleanup/capture order changed");
    backend_batch.input_ids.add_(7);
    exact(backend.execute_unplanned(backend_batch), backend_batch);
    backend.synchronize();
    require(phases.size() == 7 && backend.state().replay_count == 2,
            "backend hook ran during replay");
    backend.invalidate();
    phases.clear();
    exact(backend.execute_unplanned(backend_batch), backend_batch);
    require(phases == std::vector<int>({0, 1, 2, 0, 1, 2, 3}),
            "backend recapture did not repeat warmup cleanup");
    // Different attention shards must pick the same captured bucket while
    // returning only local rows; an idle peer still replays its whole graph.
    CudaGraphRunner dp({2, 4}, at::cuda::graph_pool_handle(),
        [&](const DecodeGraphKey& key, c10::MempoolId_t shared_pool) {
          return std::make_unique<CudaGraphBucket>(key, devices, shared_pool,
              std::make_unique<DpTestModel>(key, devices, calls),
              DpAttentionConfig{ParallelTopology(4, 2), 0, 3});
        }, devices, ForwardMode::DECODE, 1, true);
    dp.capture({ForwardMode::DECODE, 1, 4});
    dp.capture({ForwardMode::DECODE, 1, 2});
    for (int local : {0, 1, 3, 2}) {
      auto input = batch(local);
      input.forward_mode = local ? ForwardMode::DECODE : ForwardMode::IDLE;
      input.original_global_num_tokens_cpu = std::vector<std::int64_t>{local, 3};
      input.global_num_tokens_cpu = std::vector<std::int64_t>{4, 4};
      require(dp.replay_batch_size(input) == 4 && dp.can_run_graph(input),
              "DP replay used rank-local rows or ignored the idle vote");
      exact(dp.execute_unplanned(input), input);
      input.can_run_decode_cuda_graph = false;
      require(!dp.can_run_graph(input), "DP graph ignored the collective eager vote");
      input.original_global_num_tokens_cpu.reset();
      rejects([&] { (void)dp.replay_batch_size(input); });
    }
    require(dp.state().capture_count == 2 && dp.state().replay_count == 4,
            "DP local/idle replay recaptured graphs");
    std::cout << "shared_decode_runner=pass\n"
              << "devices=" << count << "\n"
              << "shape_keys_consensus_padding_lifecycle=pass\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
