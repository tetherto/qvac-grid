// The first-party fused hyperconnection kernels (kernels/csrc/qvac_grid/
// elementwise/hc_combine_norm.cuh) against the chain of packaged kernels
// they replace: hc_combine_split or hc_combine (gate, apply) followed by
// grouped_gemma_rmsnorm with the next mix's weight. Both outputs must have
// the same bits for every row count the runtime uses them for, on ordinary,
// tiny, large, saturating and non-finite inputs. hc_combine_norm_gate also
// stores the next combine's gate sums; a second launch that takes them must
// give the same bits as the stock chain for that next combine, and as the
// same launch reducing its gate itself.
//
//   hc_combine_norm_bitwise MANIFEST ARTIFACT_DIR DEVICE

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/model_loader/kernel_manifest.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"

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

constexpr std::int64_t kBranches = 4;
constexpr std::int64_t kHidden = 2560;
constexpr std::int64_t kRow = kBranches * kHidden;

bool same_bits(const at::Tensor& a, const at::Tensor& b) {
  return a.sizes() == b.sizes() &&
         at::equal(a.contiguous().view(at::kShort), b.contiguous().view(at::kShort));
}

at::Tensor bf16(at::Tensor value, const at::Device& device) {
  return value.to(device, at::kBFloat16).contiguous();
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::invalid_argument("usage: hc_combine_norm_bitwise MANIFEST ARTIFACT_DIR DEVICE");
    const char* ptx_jit = std::getenv("CUDA_DISABLE_PTX_JIT");
    if (!ptx_jit || std::string(ptx_jit) != "1")
      throw std::runtime_error("CUDA_DISABLE_PTX_JIT=1 is required");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    qvac_grid::AotKernelPackage package(qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    const qvac_grid::PackageKernels kernels(
        std::shared_ptr<const qvac_grid::AotKernelPackage>(&package, [](const auto*) {}),
        device_index);
    const std::string fused_operation = "hc_combine_norm_bf16_t_4_2560";
    const std::string stock_operation = "hyperconnection_bf16_t_2560";
    if (!kernels.has_module(fused_operation)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: the package has no " << fused_operation << " module\n";
      return 0;
    }
    const auto fused = kernels.tvm_function(fused_operation, "hc_combine_norm");
    const auto split = kernels.tvm_function(stock_operation, "hc_combine_split");
    const auto reference = kernels.tvm_function(stock_operation, "hc_combine");
    const auto norm = kernels.tvm_function(stock_operation, "grouped_gemma_rmsnorm");
    const auto gated = kernels.tvm_function(fused_operation, "hc_combine_norm_gate");

    struct Regime {
      const char* name;
      double scale;
      double inject_scale;
    };
    // The gate is 2 * sigmoid(dot / 4): the inject scales cover its linear
    // range and both saturated ends; the last regime overflows the squares.
    const Regime regimes[] = {
        {"unit", 1.0, 0.02},      {"tiny", 1.0e-4, 0.02},  {"large", 300.0, 0.02},
        {"saturated", 1.0, 5.0},  {"zero_gate", 1.0, 0.0}, {"overflow", 1.0e30, 0.02},
    };
    // hc_combine_norm serves up to 32 rows, or 512 with
    // --enable-fused-hc-combine-gate; hc_combine_norm_gate serves more.
    const std::int64_t row_counts[] = {1, 2, 3, 4, 5, 7, 8, 16, 31, 32, 33, 100, 512, 513, 1024};
    const float eps = 1.0e-6f;
    int cases = 0;
    int failures = 0;
    for (int seed = 0; seed < 6; ++seed) {
      at::manual_seed(1234 + seed);
      for (const Regime& regime : regimes) {
        const at::Tensor inject = bf16(at::randn({kBranches, kRow}) * regime.inject_scale, device);
        const at::Tensor norm_weight = bf16(at::randn({kRow}) * 0.2, device);
        const at::Tensor next_inject = bf16(at::randn({kBranches, kRow}) * regime.inject_scale, device);
        const at::Tensor next_norm_weight = bf16(at::randn({kRow}) * 0.2, device);
        for (const std::int64_t rows : row_counts) {
          at::Tensor residual = at::randn({rows, kRow}) * regime.scale;
          if (seed == 0) residual.select(0, rows - 1).narrow(0, 0, kHidden).zero_();
          if (regime.scale > 1.0e20 && seed % 2 == 1)
            residual.select(0, 0).narrow(0, 17, 3).fill_(std::numeric_limits<float>::infinity());
          residual = bf16(residual, device);
          const at::Tensor normed = bf16(at::randn({rows, kRow}), device);
          const at::Tensor block = bf16(at::randn({rows, kHidden}) * regime.scale, device);

          at::Tensor stock_combined = at::empty_like(residual);
          at::Tensor partials = at::empty({rows, 8, kBranches}, residual.options().dtype(at::kFloat));
          qvac_grid::tvm_ffi_call(split, device, block, residual, normed, inject, stock_combined,
                                  partials);
          at::Tensor stock_normalized = at::empty_like(residual);
          qvac_grid::tvm_ffi_call(norm, device, stock_combined, norm_weight, stock_normalized, eps);
          at::Tensor reference_combined = at::empty_like(residual);
          qvac_grid::tvm_ffi_call(reference, device, block, residual, normed, inject,
                                  reference_combined);

          std::string mismatch;
          if (rows <= 512) {
            at::Tensor combined = at::full_like(residual, 7.0);
            at::Tensor normalized = at::full_like(residual, 7.0);
            qvac_grid::tvm_ffi_call(fused, device, block, residual, normed, inject, norm_weight,
                                    combined, normalized, eps);
            if (!same_bits(combined, stock_combined)) mismatch += " combined";
            if (!same_bits(normalized, stock_normalized)) mismatch += " normalized";
          }
          if (!same_bits(stock_combined, reference_combined)) mismatch += " split-vs-hc_combine";

          // hc_combine_norm_gate reducing its own gate and storing the next one.
          at::Tensor gate_combined = at::full_like(residual, 7.0);
          at::Tensor gate_normalized = at::full_like(residual, 7.0);
          at::Tensor gate_sums = at::full({rows, kBranches}, 7.0, residual.options().dtype(at::kFloat));
          qvac_grid::tvm_ffi_call(gated, device, block, residual, normed, nullptr, inject,
                                  norm_weight, next_inject, gate_combined, gate_normalized, gate_sums,
                                  eps);
          if (!same_bits(gate_combined, stock_combined)) mismatch += " gate-combined";
          if (!same_bits(gate_normalized, stock_normalized)) mismatch += " gate-normalized";

          // The next combine: stock chain, carried sums, and its own reduction.
          const at::Tensor next_residual = bf16(at::randn({rows, kRow}) * regime.scale, device);
          const at::Tensor next_block = bf16(at::randn({rows, kHidden}) * regime.scale, device);
          at::Tensor next_stock_combined = at::empty_like(residual);
          qvac_grid::tvm_ffi_call(reference, device, next_block, next_residual, stock_normalized,
                                  next_inject, next_stock_combined);
          at::Tensor next_stock_normalized = at::empty_like(residual);
          qvac_grid::tvm_ffi_call(norm, device, next_stock_combined, next_norm_weight,
                                  next_stock_normalized, eps);
          for (const bool carried : {true, false}) {
            at::Tensor next_combined = at::full_like(residual, 7.0);
            at::Tensor next_normalized = at::full_like(residual, 7.0);
            if (carried) {
              qvac_grid::tvm_ffi_call(gated, device, next_block, next_residual, gate_normalized,
                                      gate_sums, next_inject, next_norm_weight, nullptr,
                                      next_combined, next_normalized, nullptr, eps);
            } else {
              qvac_grid::tvm_ffi_call(gated, device, next_block, next_residual, gate_normalized,
                                      nullptr, next_inject, next_norm_weight, nullptr,
                                      next_combined, next_normalized, nullptr, eps);
            }
            const std::string label = carried ? " next-carried" : " next-reduced";
            if (!same_bits(next_combined, next_stock_combined)) mismatch += label + "-combined";
            if (!same_bits(next_normalized, next_stock_normalized)) mismatch += label + "-normalized";
          }
          ++cases;
          if (!mismatch.empty()) {
            ++failures;
            std::cerr << "MISMATCH seed " << seed << " regime " << regime.name << " rows " << rows
                      << ":" << mismatch << "\n";
          }
        }
      }
    }
    std::cout << "hc_combine_norm_bitwise: " << cases << " cases, " << failures
              << " mismatches\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "hc_combine_norm_bitwise: " << error.what() << '\n';
    return 1;
  }
}
