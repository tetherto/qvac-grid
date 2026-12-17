#include "qvac_grid/model_executor/model_runner.h"
#include "qvac_grid/model_executor/cuda_graph_runner.h"
#include "qvac_grid/model_executor/prefill_cuda_graph_runner.h"
#include <torch/torch.h>
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}
class Graph final : public CudaGraphModel {
 public:
  explicit Graph(at::Tensor input, bool stage = false)
      : input_(std::move(input)), stage_(stage) {}
  at::Tensor prepare_replay(ForwardBatch& batch) override {
    if (stage_) {
      input_.zero_();
      input_.narrow(0, 0, batch.batch_size).copy_(batch.input_ids.reshape({-1, 1}));
    }
    return {};
  }
  void prepare_capture() override { input_.zero_(); }
  void restore_replay(ForwardBatch&, const at::Tensor&) override {}
  at::Tensor forward() override { return input_ * 2; }
 private:
  at::Tensor input_;
  bool stage_;
};
class Model final : public ExecutableModel, public PrefillCudaGraphModel {
 public:
  std::string_view architecture() const noexcept override { return "dispatch-test"; }
  std::int64_t vocab_size() const noexcept override { return 1; }
  void load_weights() override {}
  ModelRunnerOutput forward(ForwardBatch& batch, std::int64_t) override {
    ++eager_calls;
    padded = batch.prefill_cuda_graph_num_tokens;
    ModelRunnerOutput result;
    result.logits_output.next_token_logits = batch.input_ids.reshape({-1, 1}) * 2;
    return result;
  }
  void prepare_decode_graph(ForwardBatch& batch, std::int64_t bucket) override {
    if (runner_stages) {
      ExecutableModel::prepare_decode_graph(batch, bucket);
      return;
    }
    require(bucket == 4, "wrong decode bucket");
    ++graph_calls;
    input.zero_();
    input.narrow(0, 0, batch.batch_size).copy_(batch.input_ids.reshape({-1, 1}));
  }
  void capture_prefill_shape(std::int64_t, std::int64_t) override {}
  void finish_prefill_capture() override {}
  // ModelRunner::init_cuda_graphs builds both runners from these inputs.
  CudaGraphInit cuda_graph_init() override {
    CudaGraphInit init;
    if (!runner_stages) {
      CudaGraphInit::Prefill prefill;
      prefill.token_buckets = {4};
      prefill.max_capture_tokens = 4;
      prefill.model = this;
      init.prefill = std::move(prefill);
    }
    CudaGraphInit::Decode decode;
    decode.batch_sizes = {4};
    decode.make_model = [this](const DecodeGraphKey&) -> std::unique_ptr<CudaGraphModel> {
      return std::make_unique<Graph>(input, runner_stages);
    };
    init.decode = std::move(decode);
    return init;
  }
  void alloc_memory_pool() override { ++phases; }
  at::Tensor input;
  int eager_calls = 0, graph_calls = 0, phases = 0;
  bool runner_stages = false;
  std::int64_t padded = 0;
};
template <class F> void rejects(F&& f, const char* message) {
  try { f(); } catch (const std::logic_error&) { return; }
  throw std::runtime_error(message);
}
}
int main() {
  try {
    Model* model = nullptr;
    ModelRunnerConfig config;
    config.devices = {0}; config.init_collectives = false;
    ModelFactory factory;
    factory.make_model = [&](ModelRunner&) {
      auto value = std::make_unique<Model>(); model = value.get(); return value;
    };
    ModelRunner runner(config, factory);
    // Startup order: weights, pools, backends, graphs, each once.
    ForwardBatch idle;
    idle.forward_mode = ForwardMode::IDLE;
    rejects([&] { runner.alloc_memory_pool(); }, "pools allocated before weights");
    rejects([&] { (void)runner.forward(idle); }, "forward before startup");
    runner.initialize();
    rejects([&] { runner.initialize(); }, "weights loaded twice");
    rejects([&] { runner.init_attention_backends(); }, "backends before pools");
    rejects([&] { runner.init_cuda_graphs(); }, "graphs before backends");
    runner.alloc_memory_pool();
    rejects([&] { runner.alloc_memory_pool(); }, "pools allocated twice");
    require(model->phases == 1 && runner.stage() == ModelRunner::Stage::kMemoryPool,
            "alloc_memory_pool did not reach the model");
    runner.init_attention_backends();
    rejects([&] { runner.init_attention_backends(); }, "backends built twice");
    if (!torch::cuda::is_available()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: dispatch needs CUDA (startup order passed)\n";
      return 0;
    }
    model->input = at::zeros({4, 1}, at::TensorOptions().device(at::kCUDA).dtype(at::kFloat));
    runner.init_cuda_graphs();
    rejects([&] { runner.init_cuda_graphs(); }, "graphs captured twice");
    require(runner.decode_graph_runner() && runner.prefill_graph_runner() &&
            runner.memory_usage.graph_memory_usage.contains("decode") &&
            runner.memory_usage.graph_memory_usage.contains("prefill"),
            "runner did not build and account its graph runners");
    ForwardBatch batch;
    batch.batch_size = 3;
    batch.input_ids = at::arange(3, model->input.options());
    batch.forward_mode = ForwardMode::DECODE;
    auto out = runner.forward(batch);
    require(out.can_run_graph && model->graph_calls == 1 && model->eager_calls == 0,
            "decode did not bypass eager");
    require(at::equal(out.logits_output.next_token_logits, batch.input_ids.reshape({3, 1}) * 2),
            "decode graph returned wrong live rows");
    batch.decode_inputs_from_device = true;
    require(runner.forward(batch).can_run_graph && model->graph_calls == 2,
            "overlap inputs bypassed shared dispatch");
    batch.decode_inputs_from_device = false;
    batch.replace_embeds = model->input;
    require(!runner.forward(batch).can_run_graph && model->eager_calls == 1,
            "embedding overrides replayed decode graph");
    batch.replace_embeds = at::Tensor{};
    batch.forward_mode = ForwardMode::EXTEND;
    require(runner.forward(batch).can_run_graph && model->padded == 4, "prefill bucket not selected");
    batch.spec_info = std::make_shared<AttentionSpecInput>();
    batch.forward_metadata_ready = true;
    for (auto mode : {ForwardMode::EXTEND, ForwardMode::DRAFT_EXTEND_V2}) {
      batch.forward_mode = mode;
      const auto prepared = runner.forward_prepared(batch);
      require(prepared.can_run_graph && model->padded == 4 &&
              at::equal(prepared.logits_output.next_token_logits,
                        batch.input_ids.reshape({-1, 1}) * 2),
              "prepared draft bypassed prefill graph dispatch");
      {
        const ModelCaptureMode capture;
        require(!runner.forward_prepared(batch).can_run_graph && model->padded == 0,
                "enclosing speculative capture replayed a nested prefill");
      }
    }
    batch.forward_mode = ForwardMode::EXTEND;
    batch.input_ids = at::zeros({1}, model->input.options());
    require(!runner.forward_prepared(batch).can_run_graph && model->padded == 0,
            "prepared draft ignored the prefill padding bound");
    require(!runner.forward(batch).can_run_graph && model->padded == 0, "excess prefill padding");
    batch.input_ids = at::zeros({3}, model->input.options());
    batch.forward_mode = ForwardMode::TARGET_VERIFY;
    require(!runner.forward_prepared(batch).can_run_graph && model->padded == 0,
            "prepared target verify used a prefill graph");
    require(!runner.forward(batch).can_run_graph, "speculative verify used ordinary graph");
    batch.forward_mode = ForwardMode::SPLIT_PREFILL;
    require(!runner.forward(batch).can_run_graph, "split prefill used prefill graph");
    batch.forward_mode = ForwardMode::MIXED;
    batch.num_prefill_reqs = 1;
    require(!runner.forward(batch).can_run_graph, "mixed decode rows used prefill graph");
    batch.forward_mode = ForwardMode::DECODE;
    batch.batch_size = 5;
    batch.input_ids = at::zeros({5}, model->input.options());
    require(!runner.forward(batch).can_run_graph, "oversized decode used graph");
    runner.release_cuda_graphs();
    require(!runner.forward(batch).can_run_graph, "released graphs remained eligible");
    model->runner_stages = true;
    runner.init_cuda_graphs();
    batch.batch_size = 3;
    batch.input_ids = at::arange(3, model->input.options()) + 1;
    out = runner.forward(batch);
    require(out.can_run_graph && at::equal(out.logits_output.next_token_logits,
            batch.input_ids.reshape({3, 1}) * 2), "runner-owned input staging failed");
    std::cout << "model_runner_dispatch_smoke: ok\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
