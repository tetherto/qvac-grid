// QSA deterministic top-k: ragged starts, ties, padding, graph replay.
#include "qvac_grid/kernels/package_kernels.h"
#include "qvac_grid/kernels/tvm_ffi_call.h"
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <numeric>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc != 2) throw std::runtime_error("expected manifest");
    const std::filesystem::path path(argv[1]);
    auto package = std::make_shared<qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(path), path.parent_path());
    if (!package->manifest().find_flashinfer_module("topk")) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: package lacks topk recipe\n";
      return 0;
    }
    const c10::cuda::CUDAGuard guard(0);
    const auto stream = c10::cuda::getStreamFromPool(false, 0);
    const c10::cuda::CUDAStreamGuard stream_guard(stream);
    qvac_grid::PackageKernels kernels(package, 0);
    auto function = kernels.tvm_function("topk", "radix_topk_ragged_transform");
    auto check = [](cudaError_t e) {
      if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    };
    const auto cpu = at::TensorOptions().dtype(at::kInt);
    const std::vector<int> sizes{0, 1, 31, 511, 512, 513, 2047, 2048, 2049};
    const auto rows = static_cast<std::int64_t>(sizes.size());
    auto host_scores = at::empty({rows, 4096}, at::kFloat);
    auto host_starts = at::arange(rows, cpu) * 37;
    auto host_lengths = at::tensor(sizes, cpu);
    auto scores = host_scores.to(at::kCUDA);
    auto starts = host_starts.to(at::kCUDA);
    auto lengths = host_lengths.to(at::kCUDA);
    auto offsets = at::zeros_like(starts);
    auto states = at::zeros({1024 * 1024}, starts.options().dtype(at::kByte));
    for (std::int64_t k : {512, 2048}) {
      auto output = at::empty({rows, k}, starts.options());
      auto run = [&] {
        qvac_grid::tvm_ffi_call(function, at::Device(at::kCUDA, 0), scores,
            output, offsets, lengths, qvac_grid::OwnedTensor{states}, k,
            true, std::int64_t{1}, true, qvac_grid::OwnedTensor{starts});
      };
      // Build and warm up before capture. Include many equal scores.
      host_scores.zero_(); scores.copy_(host_scores); run();
      check(cudaStreamSynchronize(stream.stream()));
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t executable = nullptr;
      check(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeThreadLocal));
      run();
      check(cudaStreamEndCapture(stream.stream(), &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      for (int repeat = 0; repeat < 3; ++repeat) {
        auto values = host_scores.accessor<float, 2>();
        for (std::int64_t row = 0; row < rows; ++row)
          for (int col = 0; col < 4096; ++col)
            values[row][col] = static_cast<float>((col * 17 + row * 7 + repeat) % 32);
        auto expected = at::full({rows, k}, -1, cpu);
        auto expected_values = expected.accessor<int, 2>();
        for (std::int64_t row = 0; row < rows; ++row) {
          std::vector<int> order(sizes[row]);
          std::iota(order.begin(), order.end(), 0);
          std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return values[row][row * 37 + a] > values[row][row * 37 + b];
          });
          order.resize(std::min<std::int64_t>(k, sizes[row]));
          std::sort(order.begin(), order.end());
          std::copy(order.begin(), order.end(), &expected_values[row][0]);
        }
        scores.copy_(host_scores);
        for (int replay = 0; replay < 3; ++replay) {
          check(cudaGraphLaunch(executable, stream.stream()));
          check(cudaStreamSynchronize(stream.stream()));
          if (!at::equal(output.cpu(), expected))
            throw std::runtime_error("ragged top-k graph differs from stable-sort oracle");
        }
        run();
        if (!at::equal(output.cpu(), expected))
          throw std::runtime_error("ragged top-k eager differs from stable-sort oracle");
      }
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }
    std::cout << "PASS ragged_ties_padding=true k=512,2048 graph_replays=18\n";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n'; return 1;
  }
}
