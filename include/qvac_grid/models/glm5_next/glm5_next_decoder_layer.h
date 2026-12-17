#pragma once
#include "qvac_grid/models/glm5_next/glm5_next_moe.h"
#include "qvac_grid/layers/hyperconnection/mhc.h"
#include "qvac_grid/layers/quantization/modelopt_quant.h"
#include "qvac_grid/layers/layer_boundary/factories.h"
#include "qvac_grid/layers/layer_boundary/mhc.h"
#include "qvac_grid/distributed/dp_packed_rows.h"
#include "qvac_grid/distributed/dp_row_transport.h"
#include <functional>

namespace qvac_grid {
class NcclGroup;
// The FFN input's attention-DP gather, replaced for one boundary call.
struct Glm5NextGatherHook {
  using Gather = std::function<at::Tensor(at::Tensor, ForwardBatch&)>;
  std::function<at::Tensor(const at::Tensor&, ForwardBatch&, const Gather&)> replace;
};
// The model supplies DSA/KDA compute; shared boundaries own communication
// and the mHC residual read/update ordering.
class Glm5NextDecoderLayer {
 public:
  using Branch = std::function<at::Tensor(const at::Tensor&)>;
  Glm5NextDecoderLayer(ModelWeights&, const Glm5NextConfig&, const QuantizationConfig*,
      std::int64_t fused_shared_experts, const std::string& prefix,
      int64_t layer_id, PackageKernels&, const at::Device&, int64_t rank, int64_t tp,
      Branch attention,
      std::string moe_backend = "marlin",
      std::optional<c10::cuda::CUDAStream> alt_stream = std::nullopt, int64_t ep_size = 1,
      bool local_shared_experts = false);
  // Local shared experts: the layer takes over its FFN input's DP gather
  // through `gather` (the hook of its layer stack).
  void bind_local_moe(std::shared_ptr<NcclGroup> tp, std::shared_ptr<Glm5NextGatherHook> gather,
                      std::shared_ptr<DpPackedRowGather> packed = nullptr,
                      std::shared_ptr<DpRowTransport> returns = nullptr);
  void bind_stages(layer_boundary::LayerStack&, bool sparse, bool next_layer_sparse,
                   bool attention_over_tp, int attn_rank, int attn_size);
  // With a capture, the attention boundary reports the completed residual it
  // reads (auxiliary hidden states).
  at::Tensor forward(const at::Tensor&, ForwardBatch&,
                     layer_boundary::StageCall::Capture capture = {});
  MhcPreOutput read_attention(const at::Tensor& streams) const;
  MhcBoundaryOutput read_ffn(const at::Tensor& attention_output,
      const at::Tensor& residual, const MhcPreOutput& coefficients) const;
  at::Tensor feed_forward(const at::Tensor& input);
  at::Tensor finish_ffn(const at::Tensor& output, const MhcBoundaryOutput&) const;
  std::int64_t omitted_resident_bytes() const {
    return moe_ ? moe_->experts().omitted_resident_bytes() : 0;
  }
 private:
  struct LocalMoe;
  at::Tensor gather_local_moe(const at::Tensor& rows, ForwardBatch&,
                              const Glm5NextGatherHook::Gather& gather, LocalMoe&) const;
  at::Tensor forward_local_moe(const at::Tensor& contribution, ForwardBatch&);
  std::shared_ptr<NcclGroup> tp_group_;
  std::shared_ptr<Glm5NextGatherHook> gather_hook_;
  std::shared_ptr<DpPackedRowGather> packed_gather_;
  // Carries the FFN return; the experts write into its staging memory.
  std::shared_ptr<DpRowTransport> returns_;
  std::optional<c10::cuda::CUDAStream> alt_stream_;
  int64_t hidden_, hc_;
  bool terminal_;
  Branch attention_;
  const PackageKernels* kernels_;
  double eps_;
  std::shared_ptr<layer_boundary::MHCState> residual_;
  std::shared_ptr<layer_boundary::StageBoundary> attn_boundary_, ffn_boundary_;
  at::Tensor attn_norm_, ffn_norm_;
  std::unique_ptr<MHC> attn_mhc_, ffn_mhc_;
  AutotuneTable tuning_;
  std::unique_ptr<Glm5NextMoE> moe_;
  std::unique_ptr<DenseGatedMlp> dense_;
};
}  // namespace qvac_grid
