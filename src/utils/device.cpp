#include "qvac_grid/utils/device.h"
#include "qvac_grid/utils/confidential_compute.h"

#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAStream.h>

namespace qvac_grid {
at::Tensor async_d2h(const at::Tensor& tensor) {
  if (tensor.device().is_cpu()) return tensor;
  if (!is_pin_memory_available(tensor.device())) return tensor.to(at::kCPU);
  auto host = at::empty(tensor.sizes(), tensor.options().device(at::kCPU).pinned_memory(true));
  host.copy_(tensor, /*non_blocking=*/true);
  c10::cuda::CUDACachingAllocator::recordStream(tensor.storage().data_ptr(),
      c10::cuda::getCurrentCUDAStream(tensor.device().index()));
  return host;
}
}  // namespace qvac_grid
