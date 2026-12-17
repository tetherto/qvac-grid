#include "qvac_grid/layers/norm/fused_norm_gate.h"
#include "qvac_grid/kernels/cuda_kernel_capabilities.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace qvac_grid {
std::int64_t layer_norm_gated_block_rows(std::int64_t rows, std::int64_t hidden,
    at::ScalarType dtype, bool rms_sigmoid, bool pdl, int cc_major, int cc_minor) {
  const bool use_bt8 = rms_sigmoid ? rows >= 8 && rows <= 256 : rows == 64;
  return pdl && use_bt8 && hidden == 128 && dtype == at::kBFloat16 && cc_major == 10 &&
      cc_minor == 3 ? 8 : 32;
}

FusedRMSNormGated::FusedRMSNormGated(ModelWeights& weights, const std::string& weight_name,
    std::int64_t hidden, double eps, std::string activation, const PackageKernels& kernels,
    const at::Device& device, at::ScalarType dtype)
    : kernels_(kernels), hidden_(hidden), eps_(eps), activation_(std::move(activation)) {
  if (activation_ == "silu") activation_ = "swish";
  if (activation_ != "swish" && activation_ != "sigmoid")
    throw std::invalid_argument("FusedRMSNormGated activation must be swish, silu or sigmoid");
  if (!device.is_cuda() || device.index() != kernels.device_index() || hidden <= 0 ||
      !std::isfinite(eps) || eps <= 0)
    throw std::invalid_argument("FusedRMSNormGated requires the package device, a positive width and epsilon");
  // layer_norm_gated_fwd's D > 512 branch (layer_norm_gated_fwd_kernel1) is not packaged.
  if (hidden > 512)
    throw std::invalid_argument("FusedRMSNormGated supports D <= 512; the wide-row kernel is not packaged");
  weight_ = at::ones({hidden}, at::TensorOptions().device(device).dtype(dtype));
  weights.add(weight_name, weight_);
  pdl_ = cuda_arch_supports_pdl(device.index());
  // get_jit_cuda_arch(): the device's compute capability.
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major_, cudaDevAttrComputeCapabilityMajor, device.index()));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&cc_minor_, cudaDevAttrComputeCapabilityMinor, device.index()));
}

at::Tensor FusedRMSNormGated::forward(const at::Tensor& x_in, const at::Tensor& g_in) const {
  if (x_in.size(-1) != hidden_ || x_in.device() != weight_.device() ||
      g_in.device() != x_in.device() || g_in.size(-1) != hidden_)
    throw std::invalid_argument("FusedRMSNormGated expects x and g rows of the configured width on its device");
  // 2-D rows; a column slice of a fused projection passes its strides instead
  // of being copied.
  auto x = x_in.contiguous().view({-1, hidden_});
  const auto rows = x.size(0);
  at::Tensor g = g_in;
  bool g_strided = false;
  std::int64_t g_heads = 1, stride_tok = 0, stride_head = 0;
  if (!g.is_contiguous() && g.dim() >= 3 && g.stride(-1) == 1 && g.stride(-2) == hidden_) {
    bool leading_ones = true;
    for (std::int64_t d = 0; d + 3 < g.dim(); ++d) leading_ones = leading_ones && g.size(d) == 1;
    if (leading_ones) {
      g_strided = true;
      g_heads = g.size(-2); stride_tok = g.stride(-3); stride_head = g.stride(-2);
    }
  }
  if (!g_strided) g = g.reshape({-1, hidden_}).contiguous();
  if (g_strided ? g.size(-3) * g_heads != rows : g.size(0) != rows)
    throw std::invalid_argument("FusedRMSNormGated gate rows do not match x");
  if (!rows) return x.view(x_in.sizes());
  auto rstd = at::empty({rows}, x.options().dtype(at::kFloat));
  std::int64_t block_d = 1;
  while (block_d < hidden_) block_d *= 2;
  const auto block_t = layer_norm_gated_block_rows(rows, hidden_, x.scalar_type(),
      activation_ == "sigmoid", pdl_, cc_major_, cc_minor_);
  TritonLaunchArgs launch;
  launch.pointer(x).pointer(g).pointer(x).pointer(weight_).none().none().none().none()
      .pointer(rstd).float32(static_cast<float>(eps_)).integer(rows)
      .constexpr_int(hidden_).constexpr_int(block_t).constexpr_int(block_d)
      .constexpr_string(activation_).constexpr_bool(true).constexpr_bool(false)
      .constexpr_bool(false).constexpr_bool(true).constexpr_bool(false)
      .constexpr_bool(pdl_).constexpr_bool(g_strided).constexpr_int(g_heads)
      .integer(stride_tok).integer(stride_head);
  kernels_.launch_triton("layer_norm_gated_fwd_kernel", launch,
      pdl_ ? "{'num_warps': 4, 'launch_pdl': True, 'debug': False, 'instrumentation_mode': ''}"
           : "{'num_warps': 4, 'debug': False, 'instrumentation_mode': ''}",
      {static_cast<std::uint32_t>((rows + block_t - 1) / block_t), 1, 1},
      reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(x.device().index()).stream()));
  return x.view(x_in.sizes());
}
}  // namespace qvac_grid
