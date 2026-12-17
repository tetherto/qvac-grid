#pragma once

#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/models/glm5_next/glm5_next_draft_model.h"
#include "qvac_grid/models/glm5_next/glm5_next_executable_model.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"


namespace qvac_grid {
class Glm5NextDraftInputs;
// Checkpoint execution and DSA/KDA hooks for the shared owning EagleWorker.
// Shared runners retain fixed inputs and own all speculative captures.
class Glm5NextEagleDraftWorker final : public EagleDraftWorker, private EagleWorkerBackend {
 public:
  Glm5NextEagleDraftWorker(ModelRunner&, const Glm5NextConfig&, Glm5NextPools,
      std::unique_ptr<DraftTpModelWorker>, std::shared_ptr<PackageKernels>,
      std::int64_t width, std::int64_t max_batch, bool target_graphs, bool disable_graph_padding = false);
  ~Glm5NextEagleDraftWorker();
  std::optional<EagleStepConfig> step_config() override;
  const PackageKernels& kernels() const override { return *kernels_; }
  Sampler& sampler() override { return runner_.sampler(); }
  void capture_draft_graphs(const std::vector<std::int64_t>&);
  std::size_t draft_graph_node_count(std::int64_t, bool extend);
  void begin_sequence(std::int64_t, std::int64_t) override;
  void assign_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override;
  void end_sequence(std::int64_t) override;
  std::vector<EagleSeed> extend_prefill(std::span<const SpeculativePrefillRequest>) override;
  void prepare_step(std::span<const std::int64_t>) override;
 private:
  bool eagle_supports_dp() const override { return runner_.dp_attention_enabled(); }
  void eagle_set_dp_step(const SpeculativeDpStep*) override;
  void eagle_idle(std::size_t drafts) override;
  std::optional<std::int64_t> replay_bucket(const SpeculativeCudaGraphRunner&,
      SpeculativeCudaGraphRunner::Phase, std::int64_t local) const;
  const SpeculativeDpStep* dp_step_ = nullptr;
  std::int64_t eagle_max_batch() const override;
  bool eagle_sequence_ready(std::int64_t) const override;
  std::int64_t eagle_recurrent_slot(std::int64_t) const override;
  bool eagle_reserve(std::int64_t, std::int64_t) override;
  at::Tensor eagle_draft(const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const SpeculativeStepState&, std::size_t,
      std::span<const std::int64_t>) override;
  at::Tensor eagle_positions(const at::Tensor& p) const override { return p; }
  EagleForwardOutput eagle_verify(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&) override;
  void eagle_commit_device(const SpeculativeStep&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&) override;
  EagleForwardOutput eagle_extend(const at::Tensor&, const at::Tensor&,
      const at::Tensor&, const at::Tensor&, const at::Tensor&) override;
  void eagle_commit_host(const SpeculativeStep&, std::size_t, std::int64_t,
      std::int64_t, std::int64_t, std::span<const std::int64_t>) override;
  void eagle_abort(std::int64_t) noexcept override;
  void eagle_sync_acceptance(at::Tensor&, at::Tensor&, at::Tensor&) override;
  ModelRunner& runner_;
  Glm5NextExecutableModel& target_;
  Glm5NextPools pools_;
  std::shared_ptr<PackageKernels> kernels_;
  std::int64_t width_, max_batch_, graph_request_capacity_;
  bool target_graphs_;
  bool disable_graph_padding_;
  SpeculativeAotOps ops_;
  std::int64_t hidden_size_, index_width_, index_kpool_;
  std::vector<std::int64_t> active_rows_;
  ForwardBatch verify_batch_;
  at::Tensor extend_accept_lens_;
};
}  // namespace qvac_grid
