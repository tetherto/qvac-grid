#pragma once
#include "qvac_grid/layers/attention/gated_delta_parameters.h"
#include "qvac_grid/layers/attention/gdn_backend_core.h"
#include "qvac_grid/model_executor/piecewise_cuda_graph.h"
#include <utility>
#include <functional>
namespace qvac_grid {
struct GatedDeltaBatch;
class GDNKernelDispatcher;
enum class GDNInputProjection { Automatic, Packed, Separate };
struct GDNOutputLayout {
  std::int64_t rows_per_block = 0;
  bool pdl = true;
  // Graph adapters may provide stable singleton output storage.
  at::Tensor output, rstd;
};
struct GDNForwardLayout {
  GDNInputProjection projection = GDNInputProjection::Automatic;
  GDNCoreLayout core;
  GDNOutputLayout output;
  bool flatten_decode_gate = false;
};
struct GDNForwardStages {
  at::Tensor qkvz, ba, core, normed, output;
};
// Qwen3_5GatedDeltaNet's model-side operations, shared by both Qwen families.
// The backend owns convolution, recurrence and state; the layer owns projections
// and RMSNormGated. Launch geometry/output storage come from graph execution.
class GatedDeltaLayer : public GatedDeltaParameters {
 public:
  GatedDeltaLayer(ModelWeights& weights, const QuantizationConfig* quant_config,
      const std::string& prefix, GatedDeltaConfig config,
      const PackageKernels* kernels, const AutotuneTable* tuning,
      const at::Device& device, std::int64_t tp_rank = 0, std::int64_t tp_size = 1,
      bool batch_invariant = false);
  // Complete model-side forward, with backend-owned metadata/state and the
  // graph adapter's layout. The same path serves both Qwen families.
  [[nodiscard]] GDNForwardStages forward_stages(const at::Tensor& hidden,
      const GatedDeltaBatch& batch, const GDNLayerState& state,
      const GDNKernelDispatcher& dispatcher, const AutotuneTable* tuning,
      GDNForwardLayout layout = {},
      std::function<GDNCoreOutput(const at::Tensor&, const at::Tensor&)> backend = {}) const;
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> output_projection(
      const at::Tensor& core, const at::Tensor& z,
      GDNOutputLayout layout = {}) const;
  void set_piecewise_pool(const std::shared_ptr<PiecewiseGraphPool>& pool) {
    input_graph_.set_pool(pool); output_graph_.set_pool(pool);
  }
  std::uint64_t piecewise_replays() const {
    return input_graph_.replays() + output_graph_.replays();
  }
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> input_projections(
      const at::Tensor& hidden, const GatedDeltaBatch& batch) const;
  // Existing packed-prefill callers retain their GEMM layout until their
  // ForwardBatch migration; ordinary input_projections uses a 1024-token
  // threshold.
  [[nodiscard]] std::pair<at::Tensor, at::Tensor> packed_input_projections(
      const at::Tensor& hidden) const;
  [[nodiscard]] at::Tensor project(const LinearBase& linear, const at::Tensor& hidden) const;
  [[nodiscard]] at::Tensor gated_norm(const at::Tensor& core, const at::Tensor& z,
      std::int64_t rows_per_block = 0, bool pdl = true,
      at::Tensor output = {}, at::Tensor rstd = {}) const;
  // One mode dispatcher over projections for both families. Metadata and
  // storage are supplied by the backend; no state belongs to model weights.
  [[nodiscard]] GDNCoreOutput forward_core(const GDNKernelDispatcher& dispatcher,
      const AutotuneTable* tuning, const at::Tensor& qkvz, const at::Tensor& ba,
      const GatedDeltaBatch& batch, const GDNLayerState& state,
      GDNCoreLayout layout = {}) const;
 private:
  mutable PiecewiseCudaGraph input_graph_, output_graph_;
  const PackageKernels* layer_kernels_;
  bool batch_invariant_;
  std::int64_t sm_count_ = 0;
};
}  // namespace qvac_grid
