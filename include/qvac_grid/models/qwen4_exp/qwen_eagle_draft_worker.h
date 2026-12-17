#pragma once
#include "qvac_grid/speculative/eagle_worker.h"

namespace qvac_grid {
class QwenExecutableModel;
class QwenMtpModel;

// Model-specific metadata and state hooks; the shared draft worker owns execution.
class QwenEagleDraftWorker final : public EagleDraftWorker {
 public:
  QwenEagleDraftWorker(QwenExecutableModel&, std::unique_ptr<QwenMtpModel>, std::size_t drafts);
  ~QwenEagleDraftWorker() override;
  ModelRunner& runner() const { return draft_runner(); }
  void attach(EagleWorker&) override;
  std::optional<EagleStepConfig> step_config() override;
  std::vector<EagleSeed> extend_prefill(std::span<const SpeculativePrefillRequest>) override;
  void end_sequence(std::int64_t) override;
  const PackageKernels& kernels() const override;
  Sampler& sampler() override;
  void release_graphs() override;
 private:
  QwenExecutableModel& target_;
};
} // namespace qvac_grid
