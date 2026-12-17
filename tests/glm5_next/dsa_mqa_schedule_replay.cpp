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
    const auto* dir = std::getenv("QVAC_GRID_TEST_DSA_MQA_SCHEDULE_FIXTURE");
    if (!manifest || !dir) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: DSA manifest and MQA schedule fixture required\n"; return 77;
    }
    const c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA, 0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    auto& mqa = kernels.deep_gemm();
    TorchCheckpoint fixture(dir);
    int cases = 0;
    for (; fixture.contains("case" + std::to_string(cases) + ".step0.lengths"); ++cases) {
      const auto p = "case" + std::to_string(cases) + ".";
      const auto get = [&](const std::string& name) { return fixture.load(p + name, device); };
      auto lengths = get("step0.lengths");
      auto output = mqa.get_paged_mqa_logits_metadata(lengths);
      const auto check = [&](int step) {
        if (!at::equal(output, get("step" + std::to_string(step) + ".schedule")))
          throw std::runtime_error("paged-MQA schedule differs from pinned upstream: " + p);
      };
      check(0);
      const auto* stable = output.data_ptr();
      bool rejected = false;
      try { (void)mqa.get_paged_mqa_logits_metadata(lengths, output.to(at::kLong)); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("invalid paged-MQA metadata output was not rejected");
      rejected = false;
      try { (void)mqa.get_paged_mqa_logits_metadata(lengths.flatten()); }
      catch (const std::invalid_argument&) { rejected = true; }
      if (!rejected) throw std::runtime_error("unsupported varlen paged-MQA schedule was not rejected");
      const c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
      cudaDeviceSynchronize();
      at::cuda::CUDAGraph graph;
      graph.capture_begin(at::cuda::graph_pool_handle(), cudaStreamCaptureModeThreadLocal);
      auto retained = mqa.get_paged_mqa_logits_metadata(lengths, output);
      graph.capture_end();
      if (retained.data_ptr() != stable) throw std::runtime_error("paged-MQA schedule address changed");
      for (int step : {1, 0}) {
        lengths.copy_(get("step" + std::to_string(step) + ".lengths"));
        graph.replay(); check(step);
      }
    }
    if (!cases) throw std::runtime_error("empty paged-MQA schedule fixture");
    std::cout << "PASS " << cases << " exact Hopper MQA schedules with stable-address graph updates\n";
    return 0;
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
