#pragma once

#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/attention/vision_attention.h"

#include <memory>
#include <string>
#include <string_view>

namespace qvac_grid {

// The vision attention backend on CUDA. Priority: --mm-attention-backend,
// then the model's qkv_backend, then the platform default: SM9x "fa3", SM10x
// "fa4", other CUDA "triton_attn". "fa3" on Blackwell (SM10x and later) is
// rejected. An empty or "auto" value is unset.
[[nodiscard]] std::string determine_vision_attention_backend(
    std::string_view mm_attention_backend, std::string_view passed_backend,
    int compute_capability_major);

// TP-local attention geometry of one encoder's VisionAttention layers.
struct VisionAttentionGeometry {
  at::ScalarType dtype = at::kBFloat16;
  std::int64_t heads = 0, kv_heads = 0, head_dim = 0, head_dim_v = 0;
};

// QKV_BACKEND_IMPL[name] for the native backends: "fa3" resolves the packaged
// sgl-kernel FA3 through `selection` (architecture, sm_target, TP size), "fa4"
// compiles the vendored FA4 through the compile sidecar; "triton_attn"
// launches the prefill_attention kernel. Every other backend name is rejected
// by name. Call outside graph capture.
[[nodiscard]] std::shared_ptr<const VisionQkvBackend> make_vision_attention_backend(
    std::string_view name, const PackageKernels&, KernelSelection selection,
    const VisionAttentionGeometry&);

// Varlen vision attention over loaded sgl-kernel FA3 operators.
class VisionFlash3Attention final : public VisionQkvBackend {
 public:
  explicit VisionFlash3Attention(std::shared_ptr<const FlashAttentionOps> ops);
  [[nodiscard]] std::string_view name() const noexcept override { return "fa3"; }
  [[nodiscard]] at::Tensor forward(const at::Tensor& q, const at::Tensor& k,
      const at::Tensor& v, const VisionAttentionMetadata&, double softmax_scale) const override;

 private:
  std::shared_ptr<const FlashAttentionOps> ops_;
};

}  // namespace qvac_grid
