#include "qvac_grid/models/qwen4_exp/qwen_eagle_draft_worker.h"
#include "qvac_grid/models/qwen4_exp/qwen_executable_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_mtp_model.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"

namespace qvac_grid {
QwenEagleDraftWorker::QwenEagleDraftWorker(QwenExecutableModel& target,
    std::unique_ptr<QwenMtpModel> model, std::size_t drafts) : target_(target) {
  auto& target_runner = target.runner();
  ModelRunnerConfig config;
  config.devices = target_runner.devices();
  config.state_slots = target_runner.state_slots();
  config.max_sequence_length = model->sequence_capacity();
  config.init_collectives = false;
  config.group = target_runner.group();
  // The draft follows the target's layout: attention DP within the target's TP,
  // its attention on the target's attention-TP group.
  config.dp_attention = target_runner.dp_attention_config();
  if (config.dp_attention) config.attention_tp_group = target_runner.attention_tp_group();
  auto* payload = model.get();
  auto runner = std::make_unique<ModelRunner>(std::move(config), std::move(model));
  payload->attach_runner(*runner, drafts);
  set_draft_worker(std::make_unique<DraftTpModelWorker>(std::move(runner)));
  draft_runner().initialize();
}
QwenEagleDraftWorker::~QwenEagleDraftWorker() {
  release_graphs();
  target_.draft_ = nullptr;
  target_.draft_worker_ = nullptr;
  target_.eagle_worker_ = nullptr;
}
void QwenEagleDraftWorker::attach(EagleWorker& worker) { target_.eagle_worker_ = &worker; }
std::optional<EagleStepConfig> QwenEagleDraftWorker::step_config() {
  auto& runner = target_.runner();
  return EagleStepConfig{static_cast<EagleWorkerBackend*>(&target_), target_.speculative_ops(),
      runner.device(), runner.devices(), runner.state_slots(), target_.speculative_verify_width(),
      &runner.sampler(), &kernels()};
}
std::vector<EagleSeed> QwenEagleDraftWorker::extend_prefill(
    std::span<const SpeculativePrefillRequest> requests) {
  target_.extend_speculative_batch(requests);
  return {}; // Qwen's existing PLE/QSA hook publishes the seeds to the wrapper.
}
void QwenEagleDraftWorker::end_sequence(std::int64_t slot) { target_.end_speculative_sequence(slot); }
const PackageKernels& QwenEagleDraftWorker::kernels() const {
  return qwen_package_kernels(target_.runner().device().index());
}
Sampler& QwenEagleDraftWorker::sampler() { return target_.runner().sampler(); }
void QwenEagleDraftWorker::release_graphs() {
  target_.runner().release_speculative_graphs();
  draft_runner().release_cuda_graphs();
  if (auto* model = dynamic_cast<QwenMtpModel*>(target_.draft_)) model->release_prefill_graphs();
}

} // namespace qvac_grid
