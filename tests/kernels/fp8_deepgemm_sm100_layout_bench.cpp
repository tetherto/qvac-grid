// SM100 UE8M0 DeepGEMM block-FP8 GEMM layout measurements. For each
// (N, K) weight shape and row count M, every layout of the heuristic's
// candidate set (deep_gemm_sm100_fp8_layouts) runs the GEMM on the same
// quantized operands inside a CUDA graph (so host launch time is excluded),
// and the mean time per launch is reported next to the heuristic's choice.
// Outputs of all layouts must agree bit for bit with the heuristic's.
//
//   fp8_deepgemm_sm100_layout_bench MANIFEST ARTIFACT_DIR DEVICE "N,K;N,K;..." "M,M,..."

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/quantization/fp8.h"
#include "qvac_grid/model_loader/kernel_manifest.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::vector<std::int64_t> ints(const std::string& text, char separator) {
  std::vector<std::int64_t> values;
  std::stringstream stream(text);
  for (std::string item; std::getline(stream, item, separator);)
    if (!item.empty()) values.push_back(std::stoll(item));
  return values;
}

constexpr int kLaunches = 64;
constexpr int kReplays = 40;
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 6)
      throw std::invalid_argument(
          "usage: fp8_deepgemm_sm100_layout_bench MANIFEST ARTIFACT_DIR DEVICE \"N,K;...\" \"M,...\"");
    const int device_index = std::stoi(argv[3]);
    c10::cuda::CUDAGuard guard(device_index);
    const at::Device device(at::kCUDA, device_index);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(argv[1]), argv[2]);
    qvac_grid::PackageKernels kernels(package, device_index);
    if (!qvac_grid::package_deep_gemm_scale_ue8m0(kernels)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: the package's DeepGEMM does not take UE8M0 scales\n";
      return 0;
    }
    // CUDA graphs capture on a non-default stream.
    const c10::cuda::CUDAStreamGuard stream_guard(c10::cuda::getStreamFromPool(false, device_index));
    auto& gemm = kernels.deep_gemm();
    const auto sms = gemm.num_sms();
    const std::array<std::int64_t, 2> block{128, 128};
    std::vector<std::array<std::int64_t, 2>> shapes;
    {
      std::stringstream stream(argv[4]);
      for (std::string item; std::getline(stream, item, ';');) {
        const auto v = ints(item, ',');
        if (v.size() != 2) throw std::invalid_argument("shapes are N,K pairs");
        shapes.push_back({v[0], v[1]});
      }
    }
    const auto rows = ints(argv[5], ',');
    at::manual_seed(7);
    int failures = 0;
    for (const auto& [n, k] : shapes) {
      // A block-FP8 weight with fp32 128x128 scales, requantized as at load.
      const auto weight = (at::randn({n, k}, at::TensorOptions().device(device)) * 40).to(at::kFloat8_e4m3fn);
      const auto weight_scale =
          at::rand({(n + 127) / 128, k / 128}, at::TensorOptions().device(device)) * 0.01 + 0.001;
      const auto [req_w, req_s] = qvac_grid::requant_weight_ue8m0(weight, weight_scale, block);
      for (const auto m : rows) {
        const auto input = at::randn({m, k}, at::TensorOptions().device(device)).to(at::kBFloat16);
        const auto [q, scale] = qvac_grid::per_token_group_quant_fp8_packed_ue8m0(kernels, input, 128);
        gemm.set_sm100_fp8_layout_override(std::nullopt);
        const auto chosen = qvac_grid::deep_gemm_sm100_fp8_config(m, n, k, sms);
        const auto reference = gemm.fp8_gemm_ue8m0(q, scale, req_w, req_s);
        struct Result { qvac_grid::DeepGemmSm100Fp8Layout layout; double us; bool heuristic, same; };
        std::vector<Result> results;
        for (const auto& layout : qvac_grid::deep_gemm_sm100_fp8_layouts(m, n, k, sms)) {
          // With swapped operands block_m tiles the rows: larger tiles than
          // the rows need only add padding.
          if (layout[0] && layout[1] > std::max<std::int64_t>(32, (m + 15) / 16 * 16 + 16)) continue;
          gemm.set_sm100_fp8_layout_override(layout);
          const auto output = gemm.fp8_gemm_ue8m0(q, scale, req_w, req_s);  // compiles on first use
          cudaDeviceSynchronize();
          at::cuda::CUDAGraph graph;
          graph.capture_begin();
          for (int i = 0; i < kLaunches; ++i) (void)gemm.fp8_gemm_ue8m0(q, scale, req_w, req_s);
          graph.capture_end();
          for (int i = 0; i < 5; ++i) graph.replay();
          cudaDeviceSynchronize();
          const auto start = std::chrono::steady_clock::now();
          for (int i = 0; i < kReplays; ++i) graph.replay();
          cudaDeviceSynchronize();
          const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() /
                            (kLaunches * kReplays);
          const bool heuristic = layout[0] == chosen.swap_ab && layout[1] == chosen.block_m &&
                                 layout[2] == chosen.block_n && layout[3] == chosen.cluster_m &&
                                 layout[4] == chosen.cluster_n;
          const bool same = at::equal(output.view(at::kShort), reference.view(at::kShort));
          failures += !same;
          results.push_back({layout, us, heuristic, same});
        }
        gemm.set_sm100_fp8_layout_override(std::nullopt);
        std::sort(results.begin(), results.end(), [](const Result& a, const Result& b) { return a.us < b.us; });
        double base = 0;
        for (const auto& r : results) if (r.heuristic) base = r.us;
        std::cout << "N=" << n << " K=" << k << " M=" << m << "  heuristic " << std::fixed << std::setprecision(2)
                  << base << " us, best " << results.front().us << " us ("
                  << (base > 0 ? base / results.front().us : 0.0) << "x)\n";
        for (std::size_t i = 0; i < results.size() && i < 6; ++i) {
          const auto& r = results[i];
          std::cout << "    " << std::setw(7) << r.us << " us  swap_ab=" << r.layout[0] << " block_m=" << r.layout[1]
                    << " block_n=" << r.layout[2] << " cluster=" << r.layout[3] << "x" << r.layout[4]
                    << (r.heuristic ? "  <- heuristic" : "") << (r.same ? "" : "  OUTPUT DIFFERS") << '\n';
        }
        for (const auto& r : results)
          if (r.heuristic && &r - results.data() >= 6)
            std::cout << "    " << std::setw(7) << r.us << " us  swap_ab=" << r.layout[0] << " block_m=" << r.layout[1]
                      << " block_n=" << r.layout[2] << " cluster=" << r.layout[3] << "x" << r.layout[4]
                      << "  <- heuristic (rank " << (&r - results.data() + 1) << " of " << results.size() << ")\n";
        std::cout << std::flush;
      }
    }
    std::cout << "fp8_deepgemm_sm100_layout_bench: " << failures << " layouts with different output\n";
    return failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "fp8_deepgemm_sm100_layout_bench: FAIL: " << error.what() << '\n';
    return 1;
  }
}
