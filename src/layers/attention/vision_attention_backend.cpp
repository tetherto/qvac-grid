#include "qvac_grid/layers/attention/vision_attention_backend.h"
#include "qvac_grid/kernels/flash_attention_ops.h"
#include "qvac_grid/layers/attention/vision_flash4_attention.h"

#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <stdexcept>

namespace qvac_grid {
namespace {
// The --mm-attention-backend choices.
constexpr std::array<std::string_view, 9> supported_backends{"sdpa", "fa3", "fa4",
    "triton_attn", "ascend_attn", "aiter_attn", "flashinfer_cudnn", "amx_attn", "xpu_attn"};

bool unset(std::string_view value) { return value.empty() || value == "auto"; }

// The triton_attn backend: the prefill_attention._fwd_kernel Triton kernel.
// Launch geometry is recorded with the package; the kernel is compiled by the
// sidecar before its first eager launch.
class VisionTritonBackend final : public VisionQkvBackend {
 public:
  VisionTritonBackend(const PackageKernels& kernels, const VisionAttentionGeometry& g)
      : kernels_(kernels), geometry_(g) {
    const auto& launch = kernels.data("tuning").at("vision_triton_attention");
    block_ = launch.at("block").integer();
    if (block_ <= 0 || g.heads <= 0 || g.kv_heads <= 0 || g.heads % g.kv_heads ||
        g.head_dim <= 0 || g.head_dim_v != g.head_dim)
      throw std::invalid_argument("triton_attn vision requires valid launch geometry and matching Q/K/V head dimensions");
  }
  std::string_view name() const noexcept override { return "triton_attn"; }
  at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const VisionAttentionMetadata& metadata, double scale) const override {
    const c10::cuda::CUDAGuard guard(kernels_.device_index());
    if (q.dim() != 3 || k.dim() != 3 || v.sizes() != k.sizes() ||
        q.size(0) != k.size(0) || q.size(1) != geometry_.heads ||
        k.size(1) != geometry_.kv_heads || q.size(2) != geometry_.head_dim ||
        k.size(2) != geometry_.head_dim || q.stride(2) != 1 ||
        k.stride(2) != 1 || v.stride(2) != 1 ||
        q.scalar_type() != geometry_.dtype || k.scalar_type() != q.scalar_type() ||
        v.scalar_type() != q.scalar_type() || q.get_device() != kernels_.device_index() ||
        k.device() != q.device() || v.device() != q.device() ||
        metadata.cu_seqlens.device() != q.device() || metadata.seq_lens.device() != q.device() ||
        metadata.cu_seqlens.scalar_type() != at::kInt || metadata.seq_lens.scalar_type() != at::kInt ||
        metadata.cu_seqlens.numel() != metadata.seq_lens.numel() + 1 ||
        metadata.max_seqlen <= 0 || !std::isfinite(scale) || scale <= 0)
      throw std::invalid_argument("triton_attn vision expects matching CUDA Q/K/V and prepared int32 sequence metadata");
    auto out = at::empty_like(q);
    std::int64_t dim = 1;
    while (dim < k.size(2)) dim *= 2;
    TritonLaunchArgs args;
    args.pointer(q).pointer(k).pointer(v).float32(float(scale))
        .pointer(metadata.cu_seqlens).pointer(metadata.seq_lens).pointer(out)
        .integer(q.stride(0)).integer(q.stride(1)).integer(k.stride(0)).integer(k.stride(1))
        .integer(v.stride(0)).integer(v.stride(1)).integer(out.stride(0)).integer(out.stride(1))
        .constexpr_int(q.size(1) / k.size(1)).constexpr_int(block_).constexpr_int(dim)
        .constexpr_int(block_).constexpr_bool(false).constexpr_int(k.size(2));
    kernels_.launch_triton("sglang.kernels.ops.attention.prefill_attention._fwd_kernel", args,
        "{'num_warps': " + std::to_string(k.size(2) <= 64 ? 4 : 8) +
        ", 'num_stages': 1, 'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(metadata.seq_lens.numel()),
         static_cast<std::uint32_t>(q.size(1)),
         static_cast<std::uint32_t>((metadata.max_seqlen + block_ - 1) / block_)},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(kernels_.device_index()).stream()));
    return out;
  }
 private:
  const PackageKernels& kernels_;
  VisionAttentionGeometry geometry_;
  std::int64_t block_;
};

class VisionFlash4Backend final : public VisionQkvBackend {
 public:
  VisionFlash4Backend(const PackageKernels& kernels, const VisionAttentionGeometry& g)
      : attention_(kernels, g.dtype, g.heads, g.kv_heads, g.head_dim, g.head_dim_v) {}
  std::string_view name() const noexcept override { return "fa4"; }
  at::Tensor forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
      const VisionAttentionMetadata& metadata, double scale) const override {
    return attention_.forward(q, k, v, metadata.cu_seqlens, metadata.max_seqlen, scale);
  }

 private:
  VisionFlash4Attention attention_;
};
}  // namespace

std::string determine_vision_attention_backend(std::string_view mm_attention_backend,
    std::string_view passed_backend, int major) {
  for (const auto value : {mm_attention_backend, passed_backend})
    if (!unset(value) && std::find(supported_backends.begin(), supported_backends.end(), value) ==
        supported_backends.end())
      throw std::invalid_argument("unknown multimodal attention backend " + std::string(value));
  std::string backend;
  if (!unset(mm_attention_backend)) backend = mm_attention_backend;
  else if (!unset(passed_backend)) backend = passed_backend;
  else if (major == 9) backend = "fa3";
  else if (major == 10) backend = "fa4";
  else backend = "triton_attn";
  // Blackwell: capability majors 10, 11 and 12.
  if (backend == "fa3" && major >= 10 && major <= 12)
    throw std::invalid_argument("The 'fa3' backend is not supported on Blackwell GPUs");
  return backend;
}

VisionFlash3Attention::VisionFlash3Attention(std::shared_ptr<const FlashAttentionOps> ops)
    : ops_(std::move(ops)) {
  if (!ops_) throw std::invalid_argument("VisionFlash3Attention requires loaded FA3 operators");
}

at::Tensor VisionFlash3Attention::forward(const at::Tensor& q, const at::Tensor& k,
    const at::Tensor& v, const VisionAttentionMetadata& metadata, double scale) const {
  return ops_->varlen(q, k, v, metadata.cu_seqlens, metadata.cu_seqlens,
      metadata.max_seqlen, metadata.max_seqlen, scale);
}

std::shared_ptr<const VisionQkvBackend> make_vision_attention_backend(std::string_view name,
    const PackageKernels& kernels, KernelSelection selection, const VisionAttentionGeometry& g) {
  if (name == "fa3") {
    const auto package = kernels.package();
    if (!package) throw std::invalid_argument("vision fa3 requires a kernel package");
    return std::make_shared<VisionFlash3Attention>(std::make_shared<FlashAttentionOps>(
        package->load_c10_dispatcher(resolve_fa3_artifact(package->manifest(), selection))));
  }
  if (name == "triton_attn") return std::make_shared<VisionTritonBackend>(kernels, g);
  if (name == "fa4") return std::make_shared<VisionFlash4Backend>(kernels, g);
  throw std::invalid_argument("multimodal attention backend " + std::string(name) +
      " has no native implementation; native vision implements fa3, fa4 and triton_attn");
}

}  // namespace qvac_grid
