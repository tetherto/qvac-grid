#include "qvac_grid/mem_cache/kv_cache_copy.h"
#include "qvac_grid/utils/host_tensor.h"
#include "qvac_grid/kernels/package_kernels.h"
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <stdexcept>

namespace qvac_grid {
KvCacheCopy::KvCacheCopy(std::vector<at::Tensor> buffers, KvCacheCopyKernel kernel)
    : buffers_(std::move(buffers)), kernel_(std::move(kernel)) {
  if (buffers_.empty() || !kernel_)
    throw std::invalid_argument("KV copy needs storage and a packaged kernel");
  const auto device = buffers_.front().device();
  std::vector<std::uint64_t> pointers;
  std::vector<std::int64_t> strides;
  for (const auto& buffer : buffers_) {
    if (buffer.device() != device || buffer.dim() < 2 || buffer.size(0) == 0 ||
        !buffer.is_contiguous())
      throw std::invalid_argument("KV tiled copy needs contiguous slot buffers on one device");
    pointers.push_back(reinterpret_cast<std::uintptr_t>(buffer.data_ptr()));
    strides.push_back(buffer.stride(0) * buffer.element_size());
  }
  // The kernel uses the first buffer's stride for both the launch grid and
  // every row's copy width; reject storage that it cannot cover.
  if (strides.front() <= 0 || !std::all_of(strides.begin(), strides.end(),
      [&](auto stride) { return stride == strides.front(); }))
    throw std::invalid_argument("KV tiled copy needs equal positive slot widths");
  const auto stride = strides.front();
  const std::int64_t tile = stride >= 8192 ? 512 : stride >= 4096 ? 256 : 128;
  config_ = {tile, (stride + tile - 1) / tile, tile <= 256 ? 4 : 8,
             tile >= 512 ? 128 : 256};
  pointers_ = host_tensor(pointers, at::kUInt64, device);
  strides_ = host_tensor(strides, at::kLong, device);
  const auto dummy = at::zeros({config_.num_locs_upper},
      at::TensorOptions().device(device).dtype(at::kLong));
  kernel_(pointers_, strides_, dummy, dummy, 1, config_.num_locs_upper, config_);
}

KvCacheCopy::KvCacheCopy(std::vector<at::Tensor> buffers, const PackageKernels& kernels)
    : KvCacheCopy(std::move(buffers), [&kernels](const at::Tensor& pointers,
          const at::Tensor& strides, const at::Tensor& target, const at::Tensor& source,
          std::int64_t count, std::int64_t bucket, const KvCacheCopyConfig& config) {
        TritonLaunchArgs args;
        args.pointer(pointers).pointer(strides).pointer(target).pointer(source).integer(count)
            .constexpr_int(bucket).constexpr_int(config.bytes_per_tile);
        const auto stream = reinterpret_cast<CUstream>(
            c10::cuda::getCurrentCUDAStream(target.device().index()).stream());
        kernels.launch_triton("copy_all_layer_kv_cache_tiled", args,
            "{'num_warps': " + std::to_string(config.num_warps) +
                ", 'num_stages': 2, 'debug': False, 'instrumentation_mode': ''}",
            {static_cast<std::uint32_t>(pointers.numel()),
             static_cast<std::uint32_t>(config.byte_tiles), 1}, stream);
      }) {}

void KvCacheCopy::move(const at::Tensor& target, const at::Tensor& source) const {
  const auto valid = [&](const at::Tensor& loc) {
    return loc.defined() && loc.dim() == 1 && loc.scalar_type() == at::kLong &&
        loc.device() == pointers_.device() && loc.is_contiguous();
  };
  if (!valid(target) || !valid(source) || target.numel() != source.numel())
    throw std::invalid_argument("KV copy locations need matching contiguous int64 vectors");
  for (std::int64_t start = 0; start < target.numel(); start += config_.num_locs_upper) {
    const auto count = std::min(config_.num_locs_upper, target.numel() - start);
    std::int64_t bucket = 1;
    while (bucket < count) bucket <<= 1;
    kernel_(pointers_, strides_, target.narrow(0, start, count),
            source.narrow(0, start, count), count, bucket, config_);
  }
}
} // namespace qvac_grid
