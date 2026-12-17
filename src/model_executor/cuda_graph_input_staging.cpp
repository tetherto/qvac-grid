#include "qvac_grid/model_executor/cuda_graph_input_staging.h"
#include "qvac_grid/kernels/package_kernels.h"

#include <c10/cuda/CUDAStream.h>
#include <algorithm>

namespace qvac_grid {
namespace {
bool supported(at::ScalarType type) {
  switch (type) {
    case at::kBool: case at::kByte: case at::kChar: case at::kShort:
    case at::kInt: case at::kLong: case at::kHalf: case at::kBFloat16:
    case at::kFloat: case at::kDouble: return true;
    default: return false;
  }
}
bool integer(at::ScalarType type) { return type == at::kInt || type == at::kLong; }
using Range = std::pair<std::uintptr_t, std::uintptr_t>;
Range range(const at::Tensor& t) {
  const auto first = reinterpret_cast<std::uintptr_t>(t.data_ptr());
  std::int64_t extent = 0;
  if (t.numel()) {
    extent = 1;
    for (std::int64_t d = 0; d < t.dim(); ++d) extent += (t.size(d) - 1) * t.stride(d);
  }
  return {first, first + extent * t.element_size()};
}
bool overlaps(Range a, Range b) { return a.first < b.second && b.first < a.second; }
} // namespace

bool try_small_graph_copy(const PackageKernels& kernels, const std::vector<at::Tensor>& dsts,
                          const std::vector<at::Tensor>& srcs) {
  if (dsts.size() < 2 || dsts.size() != srcs.size() || !dsts[0].is_cuda()) return false;
  const auto device = dsts[0].device();
  std::vector<TritonLaunchArgs> sources, destinations, sizes, cols, source_strides, dest_strides;
  std::vector<std::int64_t> bits;
  std::vector<Range> src_ranges, dst_ranges;
  std::int64_t largest = 0;
  for (std::size_t i = 0; i < dsts.size(); ++i) {
    const auto& dst = dsts[i]; const auto& src = srcs[i];
    if (!supported(dst.scalar_type()) || !supported(src.scalar_type()) ||
        dst.device() != device || src.device() != device || dst.sizes() != src.sizes() ||
        (dst.dim() != 1 && dst.dim() != 2) || dst.numel() > 8192 ||
        dst.requires_grad() || src.requires_grad() || dst.is_neg() || src.is_neg()) return false;
    const bool same = dst.scalar_type() == src.scalar_type();
    if (!same && !(integer(dst.scalar_type()) && integer(src.scalar_type()))) return false;
    const auto c = std::max<std::int64_t>(dst.size(-1), 1);
    const auto ds0 = dst.dim() == 2 ? dst.stride(0) : 0, ds1 = dst.stride(-1);
    const auto ss0 = src.dim() == 2 ? src.stride(0) : 0, ss1 = src.stride(-1);
    if (ds1 <= 0 || (dst.dim() == 2 && ds0 < c * ds1)) return false;
    sources.push_back(TritonLaunchArgs().pointer(src));
    destinations.push_back(TritonLaunchArgs().pointer(dst));
    sizes.push_back(TritonLaunchArgs().integer(dst.numel()));
    cols.push_back(TritonLaunchArgs().integer(c));
    source_strides.push_back(TritonLaunchArgs().tuple({TritonLaunchArgs().integer(ss0), TritonLaunchArgs().integer(ss1)}));
    dest_strides.push_back(TritonLaunchArgs().tuple({TritonLaunchArgs().integer(ds0), TritonLaunchArgs().integer(ds1)}));
    bits.push_back(same ? dst.element_size() * 8 : 0);
    src_ranges.push_back(range(src)); dst_ranges.push_back(range(dst));
    largest = std::max(largest, dst.numel());
  }
  for (std::size_t i = 0; i < dsts.size(); ++i) {
    for (std::size_t j = 0; j < srcs.size(); ++j)
      if (overlaps(dst_ranges[i], src_ranges[j]) &&
          (i != j || dsts[i].data_ptr() != srcs[i].data_ptr() ||
           dsts[i].strides() != srcs[i].strides() || dsts[i].scalar_type() != srcs[i].scalar_type())) return false;
    for (std::size_t j = 0; j < i; ++j)
      if (overlaps(dst_ranges[i], dst_ranges[j])) return false;
  }
  if (largest) {
    TritonLaunchArgs args;
    args.tuple(sources).tuple(destinations).tuple(sizes).tuple(cols)
        .tuple(source_strides).tuple(dest_strides).constexpr_int_tuple(bits).constexpr_int(256);
    kernels.launch_triton("sglang.kernels.ops.memory.small_copy._small_copy_kernel", args,
        "{'debug': False, 'instrumentation_mode': ''}",
        {static_cast<std::uint32_t>(dsts.size()), static_cast<std::uint32_t>((largest + 255) / 256), 1},
        reinterpret_cast<CUstream>(c10::cuda::getCurrentCUDAStream(device.index()).stream()));
  }
  return true;
}
} // namespace qvac_grid
