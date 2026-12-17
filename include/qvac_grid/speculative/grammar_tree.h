#pragma once

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <optional>
#include <stdexcept>

namespace qvac_grid {

// The speculative grammar tree: tokens and branch links staged together.
// Stage before target verify; resolve after its launch and the grammar barrier.
// Waiting on this event leaves the later target forward running on the GPU.
class GrammarTree final {
public:
  static GrammarTree from_linear_chain(const at::Tensor& candidates) {
    return GrammarTree(candidates);
  }

  static GrammarTree from_device(const at::Tensor& next_token,
                                const at::Tensor& next_sibling,
                                const at::Tensor& candidates) {
    return GrammarTree(candidates, next_token, next_sibling);
  }

  const at::Tensor& resolve() const {
    if (done_) done_->synchronize();
    return host_;
  }

  const at::Tensor& next_token() const { return next_host_; }
  const at::Tensor& next_sibling() const { return sibling_host_; }

private:
  explicit GrammarTree(const at::Tensor& candidates,
                       const at::Tensor& next_token = {},
                       const at::Tensor& next_sibling = {})
      : source_(candidates), next_source_(next_token), sibling_source_(next_sibling) {
    std::optional<at::Device> device;
    for (const auto& tensor : {source_, next_source_, sibling_source_}) {
      if (!tensor.defined()) continue;
      if (tensor.dim() != 2 || tensor.scalar_type() != at::kLong ||
          !tensor.is_contiguous() || tensor.numel() == 0 ||
          tensor.sizes() != candidates.sizes() ||
          (!tensor.is_cpu() && !tensor.is_cuda()))
        throw std::invalid_argument("invalid grammar tree snapshot");
      if (tensor.is_cuda()) {
        if (device && *device != tensor.device())
          throw std::invalid_argument("grammar tree spans CUDA devices");
        device = tensor.device();
      }
    }
    const auto stage = [](const at::Tensor& tensor) {
      if (!tensor.defined()) return at::Tensor();
      if (tensor.is_cpu()) return tensor.clone();
      auto host = at::empty(tensor.sizes(), tensor.options().device(at::kCPU)
                                              .pinned_memory(true));
      host.copy_(tensor, /*non_blocking=*/true);
      return host;
    };
    const c10::cuda::OptionalCUDAGuard guard(device);
    host_ = stage(source_);
    next_host_ = stage(next_source_);
    sibling_host_ = stage(sibling_source_);
    if (device) {
      done_.emplace();
      done_->record(c10::cuda::getCurrentCUDAStream(device->index()));
    }
  }

  at::Tensor source_, next_source_, sibling_source_;
  at::Tensor host_, next_host_, sibling_host_;
  std::optional<at::cuda::CUDAEvent> done_;
};

} // namespace qvac_grid
