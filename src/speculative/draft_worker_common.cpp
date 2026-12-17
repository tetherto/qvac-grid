#include "qvac_grid/speculative/draft_worker_common.h"
#include "qvac_grid/managers/draft_tp_worker.h"
#include "qvac_grid/model_executor/model_adapter.h"
#include "qvac_grid/model_loader/model_config.h"
#include "qvac_grid/model_executor/uniform_spec_decode_graph.h"
#include "qvac_grid/speculative/dflash_info.h"

namespace qvac_grid {
std::shared_ptr<DFlashVerifyInput> make_draft_block_spec_info(
    std::int64_t draft_token_num, const at::Device& device) {
  TORCH_CHECK(draft_token_num > 0, "draft block spec info requires a positive block size");
  const auto empty = at::empty({0}, at::TensorOptions().device(device).dtype(at::kLong));
  auto spec = std::make_shared<DFlashVerifyInput>(empty, empty, draft_token_num);
  spec->capture_hidden_mode = CaptureHiddenMode::NULL_MODE;
  return spec;
}

CudaGraphInit make_draft_decode_graph_init(ModelRunner& runner,
    std::vector<std::int64_t> batch_sizes, std::int64_t width,
    std::int64_t hidden_size, at::ScalarType dtype, std::shared_ptr<NcclGroup> capture_group) {
  TORCH_CHECK(hidden_size > 0, "draft graph requires embedding geometry");
  UniformSpecGraphConfig config;
  config.capture_group = std::move(capture_group);
  config.embedding_size = hidden_size;
  config.embedding_dtype = dtype;
  config.make_spec = [device = runner.device()](const at::Tensor&, const at::Tensor&,
      std::int64_t block) { return make_draft_block_spec_info(block, device); };
  return make_uniform_spec_decode_graph_init(runner, std::move(batch_sizes), width, std::move(config));
}

ModelRunner::CaptureTailHook make_draft_sampler_capture_hook(
    std::function<void(const at::Tensor&, const at::Tensor&)> sampler) {
  return [sampler = std::move(sampler)](ModelRunner&, const ModelRunnerOutput& out,
      const ForwardBatch& batch, std::int64_t) {
    if (!out.logits_output.hidden_states.defined())
      throw std::runtime_error("draft sampler set but the draft forward has no "
          "hidden_states to capture into the graph.");
    sampler(out.logits_output.hidden_states, batch.input_ids);
  };
}
std::unique_ptr<DraftTpModelWorker> build_draft_tp_worker(
    ModelRunnerConfig config, DraftModelOptions options, const AotKernelPackage& package) {
  const auto metadata = ModelConfig::from_model_directory(options.checkpoint);
  auto adapter = find_model_adapter(metadata.architectures);
  if (!adapter || !adapter->draft_model_factory())
    throw std::invalid_argument("no native draft executable factory for checkpoint: " +
        options.checkpoint.string());
  const auto factory = adapter->draft_model_factory();
  options.attention.is_draft_worker = true;
  return std::make_unique<DraftTpModelWorker>(std::make_unique<ModelRunner>(
      std::move(config), ModelFactory{[factory, options = std::move(options), &package](ModelRunner& runner) {
        return factory(runner, options, package);
      }}));
}
}  // namespace qvac_grid
