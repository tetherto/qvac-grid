#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace qvac_grid;
namespace {
void check(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
}
int main() {
  try {
    const auto* manifest = std::getenv("QVAC_GRID_TEST_KERNEL_MANIFEST");
    if (!manifest) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: runtime-compile kernel manifest required\n";
      return 77;
    }
    c10::cuda::CUDAGuard guard(0);
    auto package = std::make_shared<AotKernelPackage>(KernelManifest::from_file(manifest),
        std::filesystem::path(manifest).parent_path());
    PackageKernels kernels(package, 0);
    const auto opts = at::TensorOptions().device(at::kCUDA, 0).dtype(at::kLong);
    // Mixed integer widths, strided 2-D fields and offset pointers. A large
    // previous batch must leave no stale padding after a smaller replay.
    auto ids = at::full({8}, -9, opts);
    auto lengths = at::full({8}, -9, opts.dtype(at::kInt));
    auto storage = at::full({8, 7}, -99, opts.dtype(at::kInt));
    auto table = storage.slice(1, 1, 7, 2);
    for (const auto n : {8, 1, 5, 0, 8}) {
      auto src = at::arange(n, opts) + 17;
      auto src_table = at::arange(n * 3, opts).view({n, 3});
      GraphInputCopyBatch batch(&kernels);
      batch.add_rows(ids, src, -1); batch.add_rows(lengths, src, 1);
      batch.add_rows(table, src_table, -7); batch.copy();
      auto expected = at::full_like(ids, -1); expected.narrow(0, 0, n).copy_(src);
      check(at::equal(ids, expected), "small-copy IDs/padding differ");
      auto expected_lengths = at::full_like(lengths, 1); expected_lengths.narrow(0, 0, n).copy_(src);
      check(at::equal(lengths, expected_lengths), "small-copy integer conversion differs");
      auto expected_table = at::full_like(table, -7); expected_table.narrow(0, 0, n).copy_(src_table);
      check(at::equal(table, expected_table), "small-copy strided table differs");
      check(storage.select(1, 0).eq(-99).all().item<bool>(), "small-copy overwrote adjacent storage");
    }
    // Preserve raw bits for floating point and bool fields; source/destination
    // aliases across fields must take the ATen selection instead.
    auto x = at::arange(33, opts.dtype(at::kFloat));
    auto y = at::empty_like(x), flag = x.gt(4), flag_out = at::empty_like(flag);
    check(try_small_graph_copy(kernels, {y, flag_out}, {x, flag}), "supported fields rejected");
    check(at::equal(x, y) && at::equal(flag, flag_out), "small-copy raw bits differ");
    check(!try_small_graph_copy(kernels, {x, y}, {y, x}), "cross-field alias accepted");
    check(!try_small_graph_copy(kernels, {lengths, y}, {x, x}), "float/int shape mismatch accepted");
    auto large = at::empty({8193}, opts);
    check(!try_small_graph_copy(kernels, {large, ids}, {large, ids}), "large fields accepted");
    // Resolve once before capture; replay changed inputs through the unchanged
    // kernel without Python/compilation inside capture.
    auto stream = c10::cuda::getStreamFromPool(false, 0);
    c10::cuda::CUDAStreamGuard stream_guard(stream);
    try_small_graph_copy(kernels, {y, flag_out}, {x, flag});
    stream.synchronize();
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    try_small_graph_copy(kernels, {y, flag_out}, {x, flag});
    graph.capture_end();
    x.fill_(7); flag.fill_(false); graph.replay();
    check(y.eq(7).all().item<bool>() && !flag_out.any().item<bool>(), "changed-input graph replay differs");
    std::cout << "small_graph_copy=ok\n";
    return 0;
  } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
