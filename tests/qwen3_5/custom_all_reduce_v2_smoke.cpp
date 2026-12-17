// CustomAllReduceV2 on two GPUs: every algorithm in eager and CUDA-graph
// mode, against the exact bfloat16 sum, plus NcclGroup's dispatch order.

#include "qvac_grid/kernels/aot_kernel_package.h"
#include "qvac_grid/distributed/collective_topology.h"
#include "qvac_grid/distributed/custom_all_reduce_v2.h"
#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include "qvac_grid/distributed/nccl_group.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const std::vector<int> kDevices{0, 1};

void expect(bool condition, const std::string& what) {
  if (!condition) throw std::runtime_error("check failed: " + what);
}

std::vector<at::Tensor> random_inputs(std::int64_t rows, std::int64_t hidden) {
  std::vector<at::Tensor> inputs;
  for (int device : kDevices) {
    const c10::cuda::CUDAGuard guard(device);
    inputs.push_back(at::randn({rows, hidden},
        at::TensorOptions().device(at::kCUDA, device).dtype(at::kBFloat16)));
  }
  return inputs;
}

// Two bfloat16 operands: one rounding of the exact sum, which is what the
// kernel's reduction produces on every rank.
at::Tensor reference_sum(const std::vector<at::Tensor>& inputs) {
  return (inputs[0].cpu().to(at::kFloat) + inputs[1].cpu().to(at::kFloat)).to(at::kBFloat16);
}

void expect_reduced(const std::vector<at::Tensor>& outputs, const at::Tensor& expected,
                    const std::string& what) {
  for (std::size_t rank = 0; rank < outputs.size(); ++rank)
    expect(at::equal(outputs[rank].cpu(), expected), what + " rank " + std::to_string(rank));
}

void synchronize() {
  for (int device : kDevices) {
    const c10::cuda::CUDAGuard guard(device);
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("cudaDeviceSynchronize");
  }
}

void check_eager(qvac_grid::CustomAllReduceV2& custom, std::int64_t rows, std::int64_t hidden,
                 const std::string& what) {
  for (int iteration = 0; iteration < 3; ++iteration) {
    const auto inputs = random_inputs(rows, hidden);
    expect(custom.should_custom_ar(inputs), what + " eligible");
    const auto outputs = custom.all_reduce(inputs);
    synchronize();
    expect_reduced(outputs, reference_sum(inputs), what);
  }
}

void check_graph(qvac_grid::CustomAllReduceV2& custom, std::int64_t rows, std::int64_t hidden,
                 const std::string& what) {
  auto inputs = random_inputs(rows, hidden);
  std::vector<at::Tensor> outputs;
  qvac_grid::MultiDeviceCudaGraph graph(kDevices);
  auto capture = custom.capture();
  graph.capture([&] {
    // The graph reads the registered input buffers at replay time.
    std::vector<at::Tensor> work;
    for (const auto& input : inputs) work.push_back(input.clone());
    expect(custom.should_custom_ar(work), what + " eligible");
    outputs = custom.all_reduce(work);
    return outputs[0];
  }, true);
  capture.finish();
  for (int iteration = 0; iteration < 4; ++iteration) {
    const auto fresh = random_inputs(rows, hidden);
    for (std::size_t rank = 0; rank < inputs.size(); ++rank) {
      const c10::cuda::CUDAGuard guard(kDevices[rank]);
      inputs[rank].copy_(fresh[rank]);
    }
    graph.replay();
    graph.synchronize();
    expect_reduced(outputs, reference_sum(fresh), what + " replay " + std::to_string(iteration));
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const std::filesystem::path manifest(argv[1]);
    auto package = std::make_shared<const qvac_grid::AotKernelPackage>(
        qvac_grid::KernelManifest::from_file(manifest), manifest.parent_path());
    const qvac_grid::PackageKernels kernels(package, kDevices.front());
    const std::string module = "custom_all_reduce_bf16_t_2_true";
    bool has_table = false;
    for (const auto& file : package->manifest().data_files())
      has_table |= file.name == "custom_all_reduce_v2";
    if (!has_table || !kernels.has_module("communicator") || !kernels.has_module(module)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: package has no CustomAllReduceV2\n";
      return 0;
    }
    if (!qvac_grid::cuda_peer_access_available(kDevices)) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: no CUDA peer access between devices 0 and 1\n";
      return 0;
    }
    int sm_count = 0;
    cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, kDevices.front());
    const auto table = qvac_grid::custom_all_reduce_v2_configs(
        kernels.data("custom_all_reduce_v2"), sm_count);
    const qvac_grid::CustomAllReduceV2Kernels entrypoints{
        reinterpret_cast<void*>(kernels.tvm_function("communicator", "register_communicator")),
        reinterpret_cast<void*>(kernels.tvm_function(module, "all_reduce"))};

    // The packaged TP2 config: 1-shot push eager; graphs above 8 MiB pull.
    {
      qvac_grid::CustomAllReduceV2 custom(kDevices, table.at(2), entrypoints);
      constexpr std::int64_t hidden = 5120;
      check_eager(custom, 1, hidden, "packaged eager push 1 row");
      check_eager(custom, 1600, hidden, "packaged eager push 1600 rows");
      check_graph(custom, 8, hidden, "packaged graph push");
      check_graph(custom, 1000, hidden, "packaged graph pull");
      expect(!custom.should_custom_ar(random_inputs(2048, hidden)), "above 16 MiB takes NCCL");
    }

    // Lowered thresholds reach every algorithm, eager and captured.
    {
      auto config = table.at(2);
      for (auto* heuristic : {&config.graph, &config.eager}) {
        heuristic->one_shot_push_threshold = 4 * 1024;
        heuristic->two_shot_push_threshold = 16 * 1024;
        heuristic->one_shot_pull_threshold = 64 * 1024;
        heuristic->two_shot_pull_threshold = 16 * 1024 * 1024;
      }
      qvac_grid::CustomAllReduceV2 custom(kDevices, config, entrypoints);
      constexpr std::int64_t hidden = 1024;
      check_eager(custom, 1, hidden, "eager 1shot_push");
      check_eager(custom, 8, hidden, "eager 2shot_push");
      check_eager(custom, 7, hidden, "eager 2shot_push uneven");
      check_graph(custom, 8, hidden, "graph 2shot_push");
      check_eager(custom, 16, hidden, "eager 1shot_pull");
      check_eager(custom, 256, hidden, "eager 2shot_pull");
      check_eager(custom, 255, hidden, "eager 2shot_pull uneven");
      check_graph(custom, 1, hidden, "graph 1shot_push");
      check_graph(custom, 16, hidden, "graph 1shot_pull");
      check_graph(custom, 256, hidden, "graph 2shot_pull");
      check_graph(custom, 255, hidden, "graph 2shot_pull uneven");
    }

    // NcclGroup: the custom all-reduce takes what it accepts, NCCL the rest.
    {
      qvac_grid::NcclGroup group(kDevices);
      group.set_custom_all_reduce(
          std::make_unique<qvac_grid::CustomAllReduceV2>(kDevices, table.at(2), entrypoints));
      constexpr std::int64_t hidden = 5120;
      for (const std::int64_t rows : {std::int64_t{4}, std::int64_t{2048}}) {
        auto tensors = random_inputs(rows, hidden);
        const auto expected = reference_sum(tensors);
        const auto before = group.custom_all_reduce_calls();
        group.all_reduce_sum(tensors);
        synchronize();
        expect_reduced(tensors, expected, "NcclGroup rows " + std::to_string(rows));
        expect(group.custom_all_reduce_calls() - before == (rows == 4 ? 1u : 0u),
               "NcclGroup dispatch rows " + std::to_string(rows));
      }
    }
    std::cout << "status=pass\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
