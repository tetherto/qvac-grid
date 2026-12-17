#pragma once

#include "qvac_grid/models/glm_moe_dsa/glm_moe_dsa_executable_model.h"
#include "qvac_grid/speculative/eagle_worker.h"
#include "qvac_grid/speculative/speculative_aot_ops.h"

#include <memory>
#include <vector>

namespace qvac_grid {

// GlmMoeDsaForCausalLM NEXTN on the shared EagleWorker (top-k 1 chain):
// the draft chain (DECODE per step), the target's
// TARGET_VERIFY over steps + 1 rows per request and the draft's
// DRAFT_EXTEND_V2 over the same window, each replayed from CUDA graphs when a
// captured bucket covers the batch and eager otherwise. Live lengths stay on
// the device, so every speculative forward takes DSA's full-context metadata.
// Under attention DP every phase runs on the synchronized round: graphs replay
// the largest shard's bucket on every shard (by the round's global votes),
// eager phases pad to the MLP-synchronized rows, and an idle shard runs each
// phase over padding rows (eagle_idle).
class GlmMoeDsaEagleDraftWorker final : public EagleDraftWorker, private EagleWorkerBackend {
 public:
  GlmMoeDsaEagleDraftWorker(ModelRunner& target, GlmMoeDsaPools pools,
      std::unique_ptr<DraftTpModelWorker> draft, std::shared_ptr<PackageKernels> kernels,
      std::int64_t width, std::int64_t max_batch, bool target_graphs = false);
  ~GlmMoeDsaEagleDraftWorker() override;
  std::optional<EagleStepConfig> step_config() override;
  const PackageKernels& kernels() const override { return *kernels_; }
  Sampler& sampler() override { return runner_.sampler(); }
  void begin_sequence(std::int64_t, std::int64_t) override;
  void assign_locations(std::int64_t, std::int64_t, std::span<const std::int32_t>) override;
  void end_sequence(std::int64_t) override;
  std::vector<EagleSeed> extend_prefill(std::span<const SpeculativePrefillRequest>) override;
  void prepare_step(std::span<const std::int64_t>) override;
  // EAGLEDraft{,Extend}CudaGraphRunner captures on the draft runner, after
  // the target's verify graphs.
  void capture_draft_graphs(const std::vector<std::int64_t>& buckets);

 private:
  bool eagle_supports_dp() const override { return runner_.dp_attention_enabled(); }
  void eagle_set_dp_step(const SpeculativeDpStep*) override;
  void eagle_idle(std::size_t drafts) override;
  // The bucket every shard replays: the largest shard's under attention DP.
  std::optional<std::int64_t> replay_bucket(const SpeculativeCudaGraphRunner&,
      SpeculativeCudaGraphRunner::Phase, std::int64_t local) const;
  const SpeculativeDpStep* dp_step_ = nullptr;
  std::int64_t eagle_max_batch() const override { return max_batch_; }
  bool eagle_sequence_ready(std::int64_t) const override;
  std::int64_t eagle_recurrent_slot(std::int64_t) const override { return 0; }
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
  void eagle_broadcast(at::Tensor&) override;

  ModelRunner& runner_;
  GlmMoeDsaExecutableModel& target_;
  GlmMoeDsaPools pools_;
  std::shared_ptr<PackageKernels> kernels_;
  std::int64_t width_, max_batch_, graph_request_capacity_, index_width_;
  bool target_graphs_;
  SpeculativeAotOps ops_;
  std::vector<std::int64_t> active_rows_;
  ForwardBatch verify_batch_;
  at::Tensor extend_accept_lens_;
};

}  // namespace qvac_grid
