#include "qvac_grid/models/deepseek_v4/deepseek_v4_stream_pool.h"

#include <array>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>

namespace qvac_grid {

c10::cuda::CUDAStream deepseek_v4_alt_stream(
    int device, std::size_t index) {
  if (device < 0 || index >= 5) {
    throw std::invalid_argument("invalid DeepSeek V4 alternate stream");
  }
  static std::mutex mutex;
  static std::map<int, std::array<c10::cuda::CUDAStream, 5>> streams;
  const std::lock_guard<std::mutex> lock(mutex);
  auto found = streams.find(device);
  if (found == streams.end()) {
    std::array<c10::cuda::CUDAStream, 5> created{
        c10::cuda::getStreamFromPool(false, device),
        c10::cuda::getStreamFromPool(false, device),
        c10::cuda::getStreamFromPool(false, device),
        c10::cuda::getStreamFromPool(false, device),
        c10::cuda::getStreamFromPool(false, device)};
    found = streams.emplace(device, std::move(created)).first;
  }
  return found->second[index];
}

bool cuda_stream_is_capturing(const c10::cuda::CUDAStream& stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  check_deepseek_cuda(cudaStreamIsCapturing(stream.stream(), &status),
                      "cudaStreamIsCapturing(DeepSeek V4)");
  return status != cudaStreamCaptureStatusNone;
}

void check_deepseek_cuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(
        std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

}  // namespace qvac_grid
