// The first-party UE8M0 quantizer with MN-major scales (kernels/csrc/qvac_grid/
// gemm/per_token_group_quant_ue8m0_mn_major.cuh) against the chain of
// kernels it replaces: per_token_group_quant_8bit_v2 (row-major UE8M0 scales)
// followed by DeepGEMM's transpose_fp32. FP8 codes and every scale the GEMM
// reads must have the same bits, and DeepGEMM's FP8 GEMM must return the same
// bits from either scale tensor and through deepgemm_w8a8_block_fp8_linear.
//
//   fp8_ue8m0_mn_major_bitwise MANIFEST ARTIFACT_DIR DEVICE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {

bool same_bytes(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() && a.scalar_type() == b.scalar_type() &&
         at::equal(a.contiguous().view(at::kByte), b.contiguous().view(at::kByte));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::invalid_argument("usage: fp8_ue8m0_mn_major_bitwise MANIFEST ARTIFACT_DIR DEVICE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::PackageKernels kernels(package, device_index);
    if (!kernels.has_module("per_token_group_quant_ue8m0_mn_major_bf16_t_true")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: the package has no "
                   "per_token_group_quant_ue8m0_mn_major_bf16_t_true module\n";
      return 0;
    }

    struct Shape {
      std::int64_t k;
      std::int64_t group;
      std::int64_t n;  // 0: quantizer and transpose only
    };
    // Block-FP8 linear shapes of the DeepSeek packages (block 128 and 32),
    // plus group counts that are not multiples of 2, 4, 8 or 16 for every
    // NaiveScheduler block size.
    const Shape shapes[] = {
        {4096, 128, 1024}, {1024, 128, 4096}, {4096, 128, 0},  {896, 128, 0},  {384, 128, 0},
        {5120, 32, 288},   {1280, 32, 4096},  {288, 32, 5120}, {1024, 32, 0},  {96, 32, 0},
        {160, 32, 0},      {5120, 32, 0},
    };
    // 1024 and more rows reach the launcher's wide-block (prefill) path for
    // every shape with at least 64 groups per row; 4099 leaves a group count
    // that is not a multiple of the wide block.
    const std::int64_t row_counts[] = {1, 2, 3, 4, 5, 7, 8, 16, 33, 64, 257, 1024, 4096, 4099};
    struct Regime {
      const char* name;
      double scale;
    };
    const Regime regimes[] = {{"unit", 1.0}, {"tiny", 1.0e-6}, {"large", 3.0e4}, {"huge", 1.0e30}};
    int cases = 0;
    int failures = 0;
    at::manual_seed(4321);
    for (const Shape& shape : shapes) {
      at::Tensor weight, weight_scale;
      if (shape.n > 0) {
        weight = (at::randn({shape.n, shape.k}) * 60.0).to(device, at::kFloat8_e4m3fn).contiguous();
        weight_scale = (at::rand({(shape.n + shape.group - 1) / shape.group, shape.k / shape.group}) *
                            1.0e-3 +
                        1.0e-4)
                           .to(device, at::kFloat)
                           .contiguous();
      }
      for (const Regime& regime : regimes) {
        for (const std::int64_t rows : row_counts) {
          at::Tensor host = at::randn({rows, shape.k}) * regime.scale;
          // An all-zero group, a group with one huge element and non-finite
          // values exercise the amax floor and the saturating conversion.
          host.select(0, 0).narrow(0, 0, shape.group).zero_();
          if (rows > 1) host.select(0, 1).narrow(0, 3, 1).fill_(3.0e38);
          if (rows > 2) {
            host.select(0, 2).narrow(0, 5, 1).fill_(std::numeric_limits<float>::infinity());
            host.select(0, 2).narrow(0, shape.group + 1, 1).fill_(
                std::numeric_limits<float>::quiet_NaN());
          }
          const at::Tensor input = host.to(device, at::kBFloat16).contiguous();

          const auto [stock_q, stock_rows] =
              qvac_grid::per_token_group_quant_fp8(kernels, input, shape.group, true);
          const at::Tensor stock_scale = kernels.deep_gemm().transpose_fp32(stock_rows);
          const auto [q, scale] =
              qvac_grid::per_token_group_quant_fp8_ue8m0_mn_major(kernels, input, shape.group);

          std::string mismatch;
          if (!same_bytes(q, stock_q)) mismatch += " codes";
          if (scale.strides() != stock_scale.strides() || !same_bytes(scale, stock_scale))
            mismatch += " scales";
          if (shape.n > 0 && regime.scale < 1.0e20) {
            const at::Tensor stock_out = kernels.deep_gemm().fp8_gemm(
                stock_q, stock_rows, weight, weight_scale, shape.group);
            const at::Tensor out =
                kernels.deep_gemm().fp8_gemm(q, scale, weight, weight_scale, shape.group);
            const at::Tensor linear = qvac_grid::deepgemm_w8a8_block_fp8_linear(
                kernels, input, weight, weight_scale, true, shape.group);
            if (!same_bytes(out, stock_out)) mismatch += " gemm";
            if (!same_bytes(linear, stock_out)) mismatch += " linear";
          }
          ++cases;
          if (!mismatch.empty()) {
            ++failures;
            std::cerr << "MISMATCH K " << shape.k << " group " << shape.group << " N " << shape.n
                      << " rows " << rows << " regime " << regime.name << ":" << mismatch << '\n';
          }
        }
      }
    }
    std::cout << "fp8_ue8m0_mn_major_bitwise: " << cases << " cases, " << failures
              << " mismatches\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "fp8_ue8m0_mn_major_bitwise: " << error.what() << '\n';
    return 1;
  }
}
