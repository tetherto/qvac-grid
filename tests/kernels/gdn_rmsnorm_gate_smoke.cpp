#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"

int main(int argc, char** argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: " << argv[0] << " QWEN_KERNEL_MANIFEST\n";
      return 2;
    }
    const at::Device device(at::kCUDA, 0);
    at::manual_seed(20260912);
    const auto bf16 = at::TensorOptions().device(device).dtype(at::kBFloat16);
    const at::Tensor x = at::randn({24, 128}, bf16);
    const at::Tensor z = at::randn({1, 24, 128}, bf16);
    const at::Tensor weight = at::randn({128}, bf16);
    at::Tensor y = at::empty_like(x);
    at::Tensor rstd = at::empty(
        {24}, at::TensorOptions().device(device).dtype(at::kFloat));
    // The package compiles its Triton kernels at run time: launch
    // _layer_norm_fwd_1pass_kernel through it (norm_before_gate, is_rms_norm,
    // activation="sigmoid", 3-D z).
    qvac_grid::PackageKernels& kernels =
        qvac_grid::qwen_package_kernels(0, argv[1]);
    qvac_grid::TritonLaunchArgs args;
    args.pointer(x)
        .pointer(y)
        .pointer(weight)
        .none()
        .pointer(z)
        .none()
        .pointer(rstd)
        .integer(x.stride(0))
        .integer(y.stride(0))
        .integer(0)
        .integer(z.stride(0))
        .integer(z.stride(1))
        .integer(24)
        .constexpr_int(128)
        .float32(1.0e-6F)
        .constexpr_int(128)   // BLOCK_N
        .constexpr_int(1)     // ROWS_PER_BLOCK
        .constexpr_bool(false)
        .constexpr_bool(true)
        .constexpr_bool(true)
        .constexpr_int(24)    // Z_HEADS
        .constexpr_bool(true)
        .constexpr_bool(true)
        .constexpr_string("sigmoid")
        .constexpr_bool(true)   // USE_GDC
        .none()                 // Q (no quant_heads)
        .none()                 // S
        .constexpr_bool(false); // QUANT
    const auto stream = c10::cuda::getCurrentCUDAStream(0);
    kernels.launch_triton(
        "_layer_norm_fwd_1pass_kernel", args,
        "{'num_warps': 1, 'launch_pdl': True, 'debug': False, "
        "'instrumentation_mode': ''}",
        {24, 1, 1}, reinterpret_cast<CUstream>(stream.stream()));
    const at::Tensor xf = x.to(at::kFloat);
    const at::Tensor reference =
        (xf * at::rsqrt(xf.square().mean(-1, true) + 1.0e-6) *
         weight.to(at::kFloat) * at::sigmoid(z.to(at::kFloat)).view({24, 128}))
            .to(at::kBFloat16);
    const double error =
        (y.to(at::kFloat) - reference.to(at::kFloat)).abs().max().item<double>();
    const bool finite = at::isfinite(y).all().item<bool>();
    std::cout << "component=gdn_rmsnorm_gate_aot\n"
              << "max_abs_error=" << error << "\n"
              << "finite=" << (finite ? "true" : "false") << "\n";
    return finite && error <= 0.03125 ? 0 : 3;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 4;
  }
}
