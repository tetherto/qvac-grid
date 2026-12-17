#pragma once

#include "qvac_grid/model_executor/multi_device_cuda_graph.h"
#include <c10/cuda/CUDACachingAllocator.h>

#include <algorithm>
#include <map>
#include <stdexcept>

namespace qvac_grid {

// Shared by one model shard's segments, never by independent model runners.
// Segment graph owners pin this pool. Cached graph-private addresses are weak
// views; eager bridges have separate ownership so captures of other segments
// or shapes cannot reclaim their live values.
struct PiecewiseGraphPool {
  c10::MempoolId_t id = at::cuda::graph_pool_handle();
  at::Tensor sentinel = at::empty({0}, at::kByte);
};

class PiecewiseCudaGraph final {
 public:
  using Tensors = std::vector<at::Tensor>;
  using Work = std::function<Tensors(const Tensors&)>;

  void set_pool(std::shared_ptr<PiecewiseGraphPool> pool) {
    if (!entries_.empty()) throw std::logic_error("cannot replace a captured piecewise pool");
    pool_ = std::move(pool);
  }

  Tensors run(const Tensors& inputs, const Work& work) {
    if (inputs.empty()) throw std::invalid_argument("piecewise graph has no inputs");
    if (!pool_) pool_ = std::make_shared<PiecewiseGraphPool>();
    std::vector<std::int64_t> key;
    std::vector<int> devices;
    for (const auto& tensor : inputs) {
      if (!tensor.is_cuda()) throw std::invalid_argument("piecewise graph input must be CUDA");
      key.push_back(tensor.device().index());
      key.push_back(static_cast<std::int64_t>(tensor.scalar_type()));
      key.push_back(tensor.dim());
      for (auto size : tensor.sizes()) key.push_back(size);
      if (std::find(devices.begin(), devices.end(), tensor.device().index()) == devices.end())
        devices.push_back(tensor.device().index());
    }
    auto& entry = entries_[key];
    Tensors first_outputs;
    if (!entry) {
      entry = std::make_unique<Entry>();
      entry->graph = std::make_unique<MultiDeviceCudaGraph>(devices, pool_->id);
      const ModelCaptureMode capture_mode;
      entry->graph->activate_streams();
      // Lazy persistent masks/workspaces must never belong to the shared
      // private pool. Earlier graphs retain raw pointers into that pool even
      // after the allocator releases their intermediate tensor ownership.
      // Warming inside the pool lets an earlier replay overwrite a later
      // kernel's persistent state, so warm before capturing.
      {
        Tensors warm_inputs;
        for (const auto& tensor : inputs)
          warm_inputs.push_back(tensor.clone(at::MemoryFormat::Contiguous));
        (void)work(warm_inputs);
        entry->graph->synchronize();
      }
      // Allocate bridges in the same pinned pool as captured intermediates.
      // They stay strongly owned through the first call, so capture follows
      // actual dataflow lifetimes; cached entries retain only weak views.
      for (int device : devices) {
        const auto stream = c10::cuda::getCurrentCUDAStream(device).stream();
        c10::cuda::CUDACachingAllocator::beginAllocateToPool(device, pool_->id,
            [stream](cudaStream_t candidate) { return candidate == stream; });
      }
      try {
        for (const auto& tensor : inputs) entry->inputs.push_back(tensor.clone(at::MemoryFormat::Contiguous));
      } catch (...) {
        for (int device : devices) {
          c10::cuda::CUDACachingAllocator::endAllocateToPool(device, pool_->id);
          c10::cuda::CUDACachingAllocator::releasePool(device, pool_->id);
        }
        throw;
      }
      for (int device : devices) c10::cuda::CUDACachingAllocator::endAllocateToPool(device, pool_->id);
      entry->graph->synchronize();
      for (std::size_t i = 0; i < inputs.size(); ++i) entry->inputs[i].copy_(inputs[i]);
      entry->graph->capture([&] {
        first_outputs = work(entry->inputs);
        return pool_->sentinel;  // Do not pin intermediate tensor ownership.
      });
      for (int device : devices) c10::cuda::CUDACachingAllocator::releasePool(device, pool_->id);
      for (const auto& tensor : first_outputs) entry->outputs.push_back(weak(tensor));
    }
    entry->graph->activate_streams();
    for (std::size_t i = 0; i < inputs.size(); ++i) entry->inputs[i].copy_(inputs[i]);
    entry->graph->replay();
    ++replays_;
    // Eager bridges must own their storage. A weak pool view is safe only
    // inside a fixed capture sequence; a later segment/shape capture can
    // otherwise reclaim it while its consumer is still using that view.
    // Copy out on the same stream before another segment can reuse the pool.
    Tensors bridges;
    bridges.reserve(entry->outputs.size());
    for (const auto& output : entry->outputs) bridges.push_back(output.clone());
    if (!first_outputs.empty())
      for (auto& input : entry->inputs) input = weak(input);
    return bridges;
  }

  std::uint64_t replays() const noexcept { return replays_; }

 private:
  static at::Tensor weak(const at::Tensor& tensor) {
    if (tensor.numel() == 0) return tensor;
    return at::from_blob(tensor.data_ptr(), tensor.sizes(), tensor.strides(), tensor.options());
  }
  struct Entry {
    Tensors inputs, outputs;
    std::unique_ptr<MultiDeviceCudaGraph> graph;
  };
  std::shared_ptr<PiecewiseGraphPool> pool_;
  std::map<std::vector<std::int64_t>, std::unique_ptr<Entry>> entries_;
  std::uint64_t replays_ = 0;
};

}  // namespace qvac_grid
