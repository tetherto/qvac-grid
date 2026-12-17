#pragma once
#include "qvac_grid/layers/moe/fused_moe.h"
#include "qvac_grid/layers/moe/humming_launcher.h"
#include "qvac_grid/layers/moe/method_config.h"

#include <ATen/core/dispatch/Dispatcher.h>

#include <memory>

namespace qvac_grid {
class AotLibrary;

// Indexed tensor-parallel and grouped expert-parallel Humming projections.
// MXFP4 supports BF16 or block-FP8 input. NVFP4 uses BF16 input, E4M3
// group scales and a per-expert global scale. The compile sidecar builds
// the kernel plans before graph capture.
class Mxfp4HummingMoEMethod final : public FusedMoEMethodBase {
 public:
  // The expert format comes from the quantization config, so the method can
  // be selected before any expert weight is bound.
  enum class Format { mxfp4, nvfp4 };
  explicit Mxfp4HummingMoEMethod(Format format = Format::mxfp4);
  ~Mxfp4HummingMoEMethod() override;
  void create_weights(FusedMoE&) override;
  void process_weights_after_loading(FusedMoE&) override;
  void create_moe_runner(FusedMoE&, const MoeRunnerConfig&) override;
  StandardCombineInput apply(FusedMoE&, const StandardDispatchOutput&) override;
  // Compiles act_and_mul and moe_fused_mul_sum for every token class a
  // forward of up to max_tokens tokens launches.
  void prepare_kernels(FusedMoE&, std::int64_t max_tokens) override;

  static void prepare_grouped_finalize(const PackageKernels& kernels, std::int64_t hidden, std::int64_t top_k);
  bool supports_deferred_finalize() const override {
    return config_.num_local_experts < config_.num_experts;
  }
  bool maps_local_experts(std::int64_t slots) const override;
  at::Tensor finalize_deferred(const DeferredFinalizeOutput&, const at::Tensor& shared) override;
  // Writes the grouped finalize into `destination`, a contiguous BF16 tensor
  // of the shared output's shape that overlaps none of the operands. An
  // undefined destination allocates the result.
  at::Tensor finalize_deferred_into(const DeferredFinalizeOutput&, const at::Tensor& shared,
                                    const at::Tensor& destination) override;

  [[nodiscard]] at::Tensor forward(const at::Tensor& hidden, const at::Tensor& weights,
                                   const at::Tensor& ids) const;

 private:
  // `table`: the dispatcher's global -> local table when `ids` are global
  // (maps_local_experts), else undefined.
  [[nodiscard]] StandardCombineInput run_experts(const at::Tensor& hidden, const at::Tensor& weights,
                                                const at::Tensor& ids, bool defer_finalize,
                                                const at::Tensor& table = {}) const;
  // The grouped expert-parallel launch. A defined `destination` reads the
  // exact local route count back and receives the finalized output.
  [[nodiscard]] StandardCombineInput grouped_experts(const at::Tensor& hidden, const at::Tensor& weights,
                                                    const at::Tensor& ids, bool defer_finalize,
                                                    const at::Tensor& table,
                                                    const at::Tensor& destination) const;
  struct Alignment {
    at::Tensor sorted_ids, expert_ids, num_tokens_padded;
  };
  [[nodiscard]] Alignment align(const at::Tensor& topk_ids, std::int64_t block_size) const;
  at::Tensor indexed_forward(const at::Tensor& hidden, const at::Tensor& weights,
                             const at::Tensor& ids) const;
  void activation(const at::Tensor& gate_up, at::Tensor& output) const;
  void fused_mul_sum(const at::Tensor& down, const at::Tensor& topk_weights,
                     const at::Tensor& topk_ids, at::Tensor& output) const;
  [[nodiscard]] std::string plan_entry(const char* sublayer, std::int64_t shape_n,
                                       std::int64_t shape_k, bool channel_global = false) const;

  Format format_;
  Mxfp4MoeWeights weights_;
  at::Tensor global13_, global2_;
  const PackageKernels* kernels_ = nullptr;
  // The package's one-launch route permutation, when it has the module:
  // up to 64 local experts, mapped, and up to 256 local experts.
  void* route_permute_prepare_ = nullptr;
  void* route_permute_mapped_ = nullptr;
  void* route_permute_wide_ = nullptr;
  MoeRunnerConfig config_;
  int device_ = 0;
  std::int64_t l2_cache_bytes_ = 0;
  bool quantize_activations_ = true;
  std::string device_name_;
  std::unique_ptr<humming::HummingGemm> w13_, w2_;
  // The transformed experts (shared with the layer's parameters).
  at::Tensor w13_weight_, w13_scale_, w2_weight_, w2_scale_;
  at::Tensor locks_;
  std::shared_ptr<AotLibrary> c10_library_;
  std::optional<c10::OperatorHandle> align_op_;
  // Unclamped gated SiLU; unset when the activation has a clamp.
  std::optional<c10::OperatorHandle> silu_and_mul_op_;
  // A checkpoint source's weight registry, re-pointed at the prepared
  // experts after loading.
  ModelWeights* registry_ = nullptr;
  std::string registry_prefix_;
  std::unique_ptr<MoeRunner> runner_;
};
}  // namespace qvac_grid
