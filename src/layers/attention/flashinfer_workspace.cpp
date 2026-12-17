#include "qvac_grid/layers/attention/flashinfer_workspace.h"

#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace qvac_grid {

at::Tensor flashinfer_cache_buffer(std::string_view name, std::int64_t bytes,
    const at::Device& device, bool zero_init) {
  if (!device.is_cuda() || !device.has_index() || bytes < 0)
    throw std::invalid_argument("FlashInfer cache requires an indexed CUDA device and nonnegative byte count");
  static std::mutex mutex;
  static std::map<std::pair<std::string, int>, at::Tensor> buffers;
  static std::vector<at::Tensor> retired;
  const std::lock_guard lock(mutex);
  auto& buffer = buffers[{std::string(name), device.index()}];
  if (!buffer.defined() || buffer.numel() < bytes) {
    if (buffer.defined()) retired.push_back(buffer);
    const auto options = at::TensorOptions().device(device).dtype(at::kByte);
    buffer = zero_init ? at::zeros({bytes}, options) : at::empty({bytes}, options);
  }
  return buffer;
}

}  // namespace qvac_grid
