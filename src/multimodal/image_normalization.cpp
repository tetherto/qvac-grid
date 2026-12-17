#include "qvac_grid/multimodal/image_normalization.h"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <algorithm>
#include <list>
#include <mutex>

namespace qvac_grid {
struct ImageNormalization::Impl {
  struct Entry {
    at::Device device;
    double rescale_factor;
    std::vector<float> mean_values, std_values;
    at::Tensor mean, std;
    at::cuda::CUDAEvent ready;
    std::vector<c10::StreamId> streams;
  };
  std::mutex mutex;
  std::list<Entry> entries;
};

ImageNormalization::ImageNormalization():impl_(std::make_shared<Impl>()) {}

at::Tensor ImageNormalization::rescale_and_normalize(at::Tensor images,
    bool do_rescale, double rescale_factor, bool do_normalize,
    const std::vector<float>& mean_values, const std::vector<float>& std_values) const {
  if (!do_normalize) {
    if (do_rescale) images.mul_(rescale_factor);
    return images;
  }
  at::Tensor mean, std;
  if (do_rescale) {
    // The fused mean/std/rescale device constants live in a 10-entry LRU.
    // Recreating them here introduces two blocking H2D copies per image, even
    // when both normalization parameters and device agree.
    std::lock_guard lock(impl_->mutex);
    auto found=std::find_if(impl_->entries.begin(),impl_->entries.end(),
        [&](const Impl::Entry& e) {
          return e.device==images.device() && e.rescale_factor==rescale_factor &&
              e.mean_values==mean_values && e.std_values==std_values;
        });
    if (found==impl_->entries.end()) {
      impl_->entries.emplace_front(Impl::Entry{images.device(),rescale_factor,
          mean_values,std_values,
          (at::tensor(mean_values).to(images.device())*(1.0/rescale_factor)).view({-1,1,1}),
          (at::tensor(std_values).to(images.device())*(1.0/rescale_factor)).view({-1,1,1}),{},{}});
      found=impl_->entries.begin();
      if (images.is_cuda()) {
        const auto stream=c10::cuda::getCurrentCUDAStream(images.get_device());
        found->ready.record(stream);
        found->streams.push_back(stream.id());
      }
      if (impl_->entries.size()>10) impl_->entries.pop_back();
    } else {
      impl_->entries.splice(impl_->entries.begin(),impl_->entries,found);
    }
    mean=found->mean;
    std=found->std;
    if (images.is_cuda()) {
      const auto stream=c10::cuda::getCurrentCUDAStream(images.get_device());
      // Explicit multiple processor workers can consume the cache on a
      // different stream. Preserve readiness and eviction lifetime there.
      if (std::find(found->streams.begin(),found->streams.end(),stream.id())==found->streams.end()) {
        found->ready.block(stream);
        c10::cuda::CUDACachingAllocator::recordStream(mean.storage().data_ptr(),stream);
        c10::cuda::CUDACachingAllocator::recordStream(std.storage().data_ptr(),stream);
        found->streams.push_back(stream.id());
      }
    }
  } else {
    mean=at::tensor(mean_values).to(images.device()).view({-1,1,1});
    std=at::tensor(std_values).to(images.device()).view({-1,1,1});
  }
  images.sub_(mean).div_(std);
  return images;
}
} // namespace qvac_grid
