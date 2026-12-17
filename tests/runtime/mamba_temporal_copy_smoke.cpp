#include "qvac_grid/mem_cache/mamba_state_pool.h"

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

void check_copy(at::Device device, bool packed) {
  // Nine 8-MiB temporal slots cross the 64-MiB gather boundary. Packed
  // storage counts every layer in a slot; unpacked storage copies per layer.
  constexpr std::int64_t rows = 9;
  const auto layers = packed ? 2 : 1;
  const auto width = packed ? 1024 : 2048;
  qvac_grid::MambaStatePool pool(2 * rows, device);
  if (packed)
    pool.reserve_gdn_layers(layers, 2, 2, 1, width, 1024, at::kFloat, at::kFloat);
  for (int layer = 0; layer < layers; ++layer)
    pool.register_gdn_layer(2, 2, 1, width, 1024, at::kFloat, at::kFloat);
  pool.register_ple_layer(2, 2, 0, at::kFloat);
  const auto options = at::TensorOptions().device(device).dtype(at::kInt);
  auto source = at::arange(1, rows + 1, options);
  auto target = at::arange(rows + 1, 2 * rows + 1, options);
  const auto seed = [&](int iteration) {
    for (int layer = 0; layer < layers; ++layer) {
      pool.gdn_temporal_state(layer).fill_(-1);
      pool.gdn_convolution_state(layer).fill_(-1);
      for (int row = 1; row <= rows; ++row) {
        pool.gdn_temporal_state(layer)[row].fill_(100 * iteration + 10 * layer + row);
        pool.gdn_convolution_state(layer)[row].fill_(row + iteration);
      }
    }
    pool.ple_convolution_state(0).fill_(-1);
    for (int row = 1; row <= rows; ++row)
      pool.ple_convolution_state(0)[row].fill_(row + iteration);
  };
  const auto verify = [&](int iteration, bool reversed) {
    for (int layer = 0; layer < layers; ++layer) {
      for (int row = 1; row <= rows; ++row) {
        const auto from = reversed ? rows + 1 - row : row;
        require(pool.gdn_temporal_state(layer)[row + rows]
                    .eq(100 * iteration + 10 * layer + from).all().item<bool>(),
                "temporal copy differs across chunk boundary");
        require(pool.gdn_temporal_state(layer)[row]
                    .eq(100 * iteration + 10 * layer + row).all().item<bool>(),
                "checkpoint copy overwrote live source");
        require(pool.gdn_convolution_state(layer)[row + rows]
                    .eq(from + iteration).all().item<bool>(), "convolution copy differs");
      }
      require(pool.gdn_temporal_state(layer)[0].eq(-1).all().item<bool>(),
              "checkpoint copy wrote padding");
    }
    for (int row = 1; row <= rows; ++row)
      require(pool.ple_convolution_state(0)[row + rows]
                  .eq((reversed ? rows + 1 - row : row) + iteration).all().item<bool>(),
              "checkpoint copy lost sibling state");
  };
  seed(1);
  if (device.is_cuda()) {
    auto* allocator = c10::cuda::CUDACachingAllocator::get();
    const auto all = static_cast<std::size_t>(c10::CachingAllocator::StatType::AGGREGATE);
    c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
    allocator->resetPeakStats(device.index());
    const auto before = allocator->getDeviceStats(device.index()).allocated_bytes[all].current;
    pool.copy_device_slots(source, target, /*disjoint=*/true);
    c10::cuda::getCurrentCUDAStream(device.index()).synchronize();
    const auto scratch = allocator->getDeviceStats(device.index()).allocated_bytes[all].peak - before;
    require(scratch <= 65 * 1024 * 1024, "temporal gather exceeds T scratch bound");
    std::cout << "packed=" << packed << " peak_scratch_bytes=" << scratch << '\n';
  } else {
    pool.copy_device_slots(source, target, /*disjoint=*/true);
  }
  verify(1, false);
  if (device.is_cuda()) {
    at::cuda::CUDAGraph graph;
    graph.capture_begin();
    pool.copy_device_slots(source, target, /*disjoint=*/true);
    graph.capture_end();
    for (int iteration = 2; iteration <= 3; ++iteration) {
      seed(iteration);
      // Mutate the retained index tensor as well as live state after capture.
      source.copy_(at::arange(1, rows + 1, options).flip({0}));
      graph.replay();
      verify(iteration, true);
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool gpu = argc == 2 && std::string_view(argv[1]) == "--cuda";
    if (gpu) {
      int count = 0;
      if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
      const at::Device device(at::kCUDA, 0);
      c10::cuda::CUDAGuard device_guard(device);
      c10::cuda::CUDAStreamGuard stream(c10::cuda::getStreamFromPool(false, 0));
      check_copy(device, true);
      check_copy(device, false);
    } else {
      check_copy(at::Device(at::kCPU), true);
      check_copy(at::Device(at::kCPU), false);
    }
    std::cout << "bounded temporal copy exact\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
