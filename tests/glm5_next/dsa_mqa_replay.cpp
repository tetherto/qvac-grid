#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/deep_gemm_aot.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/model_loader/torch_checkpoint.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <cstdlib>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_DSA_MANIFEST");
    const auto* dir = std::getenv("QVAC_GRID_TEST_DSA_MQA_FIXTURE");
    if (!manifest || !dir) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest and MQA fixture required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto& mqa = kernels.deep_gemm();
    TorchCheckpoint fixture(dir);
    int cases = 0;
    std::int64_t exact = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".meta"); ++cases) {
      const auto p = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name, at::Device dev = at::Device(at::kCUDA, 0)) {
        return fixture.load(p + name, dev);
      };
      const auto meta = get("meta", at::kCPU);
      const auto* m = meta.const_data_ptr<std::int64_t>();
      const bool paged = m[0];
      auto q = get("step0.q"), weights = get("step0.weights");
      auto k = get(paged ? "step0.cache" : "step0.k");
      auto scale = paged ? at::Tensor() : get("step0.scale");
      auto starts = paged ? at::Tensor() : get("starts");
      auto ends = paged ? at::Tensor() : get("ends");
      auto context = paged ? get("context") : at::Tensor();
      auto table = paged ? get("table") : at::Tensor();
      auto schedule = paged ? get("schedule") : at::Tensor();
      const auto run = [&] {
        return paged ? mqa.fp8_paged_mqa_logits(q, k, weights, context, table, schedule, m[1])
                     : mqa.fp8_mqa_logits(q, k, scale, weights, starts, ends, m[1]);
      };
      const auto check = [&](const at::Tensor& actual, int step) {
        const auto stage = "step" + std::to_string(step) + ".";
        const auto ref = get(stage + "logits");
        const auto layout = get(stage + "layout", at::kCPU);
        const auto* l = layout.const_data_ptr<std::int64_t>();
        if (actual.scalar_type() != at::kFloat || actual.sizes() != ref.sizes() ||
            actual.size(0) != l[0] || actual.size(1) != l[1] || actual.stride(0) != l[2])
          throw std::runtime_error("DSA MQA output layout differs: " + p);
        auto a = actual.cpu(), r = ref.cpu();
        auto lower = paged ? at::Tensor() : starts.cpu();
        auto upper = paged ? context.cpu().flatten() : ends.cpu();
        for (std::int64_t row = 0; row < a.size(0); ++row) {
          const auto begin = paged ? 0 : lower[row].item<std::int32_t>();
          const auto end = upper[row].item<std::int32_t>();
          // Every other column is left uninitialized when cleaning is
          // disabled. Never compare those bytes or count them as parity.
          const auto offset = paged || m[1] ? 0 : begin;
          const auto count = end - begin;
          auto av = a[row].narrow(0, offset, count), rv = r[row].narrow(0, offset, count);
          if (!at::equal(av.view(at::kByte), rv.view(at::kByte))) {
            std::cerr << p << "step=" << step << " row=" << row << " max_abs="
                      << (av - rv).abs().max().item<float>() << '\n';
            throw std::runtime_error("DSA MQA valid scores differ from pinned upstream");
          }
          exact += count;
        }
      };
      check(run(), 0);  // compile/load every specialization before capture
      const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
      cudaDeviceSynchronize();
      at::Tensor output;
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      output = run(); graph.capture_end();
      for (int step : {1, 0}) {
        const auto stage = "step" + std::to_string(step) + ".";
        q.copy_(get(stage + "q")); weights.copy_(get(stage + "weights"));
        k.copy_(get(stage + (paged ? "cache" : "k")));
        if (!paged) scale.copy_(get(stage + "scale"));
        graph.replay(); check(output, step);
      }
      std::cout << p << "exact eager and two graph replays\n";
    }
    if (!cases) throw std::runtime_error("empty DSA MQA fixture");
    std::cout << "PASS " << cases << " exact Hopper MQA cases, " << exact
              << " valid FP32 scores; padding excluded as upstream leaves it unwritten\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
