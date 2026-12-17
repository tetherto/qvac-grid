#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/layers/moe/topk_triton.h"
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <filesystem>
#include <iostream>

using namespace qvac_grid;
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_KERNEL_MANIFEST");
    if (!manifest || !std::filesystem::is_regular_file(manifest) || !c10::cuda::device_count()) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: CUDA and routing kernel manifest required\n";
      return 77;
    }
    c10::cuda::CUDAGuard guard(0);
    const at::Device device(at::kCUDA,0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package,0);
    TopKConfig config; config.top_k=3;
    TopK topk(config, make_triton_topk_kernel(config,kernels,device));
    for (const auto rows : {1,4,7}) {
      auto scores = at::arange(16,at::TensorOptions().device(device).dtype(at::kFloat)).repeat({rows,1});
      auto hidden = at::zeros({rows,8},scores.options());
      const auto first = topk.forward(hidden,scores);
      const auto ids = first.topk_ids.clone(), weights = first.topk_weights.clone();
      const auto second = topk.forward(hidden,-scores);
      if (!at::equal(first.topk_ids,ids) || !at::equal(first.topk_weights,weights) ||
          at::equal(first.topk_ids,second.topk_ids))
        throw std::runtime_error("successive routing calls alias output storage");
      const auto expected = std::get<1>(scores.topk(3,-1));
      if (!at::equal(ids.to(at::kLong),expected))
        throw std::runtime_error("routing IDs differ from unique-score reference");
    }
    std::cout << "routing outputs survive subsequent eager calls\n";
  } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
