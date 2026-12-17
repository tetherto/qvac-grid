#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#include <torch/torch.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"

namespace {

void check_cuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
  }
}

} // namespace

int main() {
  try {
    if (torch::cuda::device_count() < 2) {
      std::cout << "QVAC_GRID_TEST_SKIPPED: multi-device CUDA graph smoke "
                   "needs two GPUs\n";
      return 0;
    }

    constexpr std::int64_t kElements = 1 << 20;
    const std::vector<int> devices{0, 1};
    std::vector<c10::cuda::CUDAStream> alt_streams;
    std::vector<std::unique_ptr<at::cuda::CUDAEvent>> fork_events;
    std::vector<std::unique_ptr<at::cuda::CUDAEvent>> join_events;
    std::vector<at::Tensor> inputs;
    alt_streams.reserve(devices.size());
    fork_events.reserve(devices.size());
    join_events.reserve(devices.size());
    inputs.reserve(devices.size());
    for (const int device : devices) {
      alt_streams.push_back(c10::cuda::getStreamFromPool(false, device));
      fork_events.push_back(std::make_unique<at::cuda::CUDAEvent>());
      join_events.push_back(std::make_unique<at::cuda::CUDAEvent>());
      inputs.push_back(at::full({kElements}, device + 1.0F,
                                at::TensorOptions()
                                    .device(at::Device(at::kCUDA, device))
                                    .dtype(at::kFloat)));
    }

    std::vector<at::Tensor> outputs;
    std::vector<std::uintptr_t> captured_temporary_addresses(devices.size());
    qvac_grid::MultiDeviceCudaGraph graph(devices);
    graph.capture(
        [&] {
          std::vector<c10::cuda::CUDAStream> main_streams;
          std::vector<at::Tensor> temporaries;
          main_streams.reserve(devices.size());
          temporaries.reserve(devices.size());
          outputs.clear();
          outputs.reserve(devices.size());
          for (std::size_t rank = 0; rank < devices.size(); ++rank) {
            check_cuda(cudaSetDevice(devices[rank]),
                       "cudaSetDevice(child-stream fork)");
            main_streams.push_back(
                c10::cuda::getCurrentCUDAStream(devices[rank]));
            fork_events[rank]->record(main_streams.back());
            fork_events[rank]->block(alt_streams[rank]);
            c10::cuda::setCurrentCUDAStream(alt_streams[rank]);
            temporaries.push_back(at::empty_like(inputs[rank]));
            captured_temporary_addresses[rank] =
                reinterpret_cast<std::uintptr_t>(temporaries.back().data_ptr());
            temporaries.back().copy_(inputs[rank]);
            temporaries.back().add_(10.0F + rank);
            outputs.push_back(temporaries.back().narrow(0, 0, 1).clone());
            join_events[rank]->record(alt_streams[rank]);
            c10::cuda::setCurrentCUDAStream(main_streams[rank]);
            join_events[rank]->block(main_streams[rank]);
          }
          return outputs.front();
        },
        /*warm_up=*/true);

    // A graph-private child-stream temporary must not be returned to the
    // ordinary stream pool when capture ends.  Allocate matching live tensors
    // on those same child streams; replay may not alias or overwrite them.
    std::vector<at::Tensor> sentinels;
    sentinels.reserve(devices.size());
    std::vector<bool> reused_capture_address;
    reused_capture_address.reserve(devices.size());
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      const c10::cuda::CUDAStreamGuard guard(alt_streams[rank]);
      sentinels.push_back(at::full_like(inputs[rank], 97.0F + rank));
      reused_capture_address.push_back(
          reinterpret_cast<std::uintptr_t>(sentinels.back().data_ptr()) ==
          captured_temporary_addresses[rank]);
      check_cuda(cudaStreamSynchronize(alt_streams[rank].stream()),
                 "cudaStreamSynchronize(sentinel initialization)");
    }

    graph.replay();
    graph.synchronize();
    bool exact = true;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
      const float expected_output =
          static_cast<float>(devices[rank] + 11 + rank);
      exact = exact && at::all(outputs[rank] == expected_output).item<bool>();
      exact = exact && at::all(sentinels[rank] == 97.0F + rank).item<bool>();
    }

    std::cout << "component=multi_device_cuda_graph\n"
              << "devices=2\n"
              << "root_alt_reused_by_general_pool="
              << (reused_capture_address[0] ? "true" : "false") << "\n"
              << "secondary_alt_reused_by_general_pool="
              << (reused_capture_address[1] ? "true" : "false") << "\n"
              << "child_stream_storage_isolated=" << (exact ? "true" : "false")
              << "\n";
    return exact ? 0 : 3;
  } catch (const c10::Error &error) {
    std::cerr << error.what() << "\n";
    return 4;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 5;
  }
}
