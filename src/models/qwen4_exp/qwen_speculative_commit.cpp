#include "qvac_grid/models/qwen4_exp/qwen_speculative_commit.h"

#include <c10/cuda/CUDAStream.h>

#include <array>
#include <cstdint>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qvac_grid/layers/attention/gdn_verify_tuples.h"
#include "qvac_grid/mem_cache/mamba_state_pool.h"
#include "qvac_grid/models/qwen4_exp/qwen_package_kernels.h"
#include "qvac_grid/kernels/triton_specialization.h"

namespace qvac_grid {
namespace {

constexpr std::int64_t kBlock = 1024;  // BLOCK_SIZE for both kernels

std::uint32_t u32(std::int64_t value) {
  return static_cast<std::uint32_t>(value);
}

std::int64_t cdiv(std::int64_t a, std::int64_t b) { return (a + b - 1) / b; }

std::string options() { return "{'debug': False, 'instrumentation_mode': ''}"; }

CUstream current_stream(const at::Device &device) {
  return reinterpret_cast<CUstream>(
      c10::cuda::getCurrentCUDAStream(device.index()).stream());
}

// fused_conv_window_scatter_multi's int64 meta row for one (dst, src window
// view) pair: src_ptr, dst_ptr, elem, s_l, s_r, s_s, s_d, s_w, d_l, d_r,
// block_start, last_axis. The device copy is cached by the row itself, so a
// reallocated pool or a different layout gets its own row.
at::Tensor window_meta(const at::Tensor &dst, const at::Tensor &src) {
  using Row = std::array<std::int64_t, 12>;
  const Row row{reinterpret_cast<std::int64_t>(src.data_ptr()),
                reinterpret_cast<std::int64_t>(dst.data_ptr()),
                dst.size(2) * dst.size(3),
                src.stride(0),
                src.stride(1),
                src.stride(2),
                src.stride(3),
                src.stride(4),
                dst.stride(0),
                dst.stride(1),
                0,
                dst.size(3)};
  static std::mutex mutex;
  static std::map<std::pair<Row, c10::DeviceIndex>, at::Tensor> cache;
  const std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(row, dst.device().index());
  auto found = cache.find(key);
  if (found != cache.end())
    return found->second;
  at::Tensor meta =
      at::tensor(std::vector<std::int64_t>(row.begin(), row.end()), at::kLong)
          .to(dst.device());
  return cache.emplace(key, std::move(meta)).first->second;
}

// _fused_conv_window_scatter_multi_kernel over one convolution type.
void scatter_windows(const PackageKernels &kernels, const at::Tensor &meta,
                     const at::Tensor &dst, const at::Tensor &slots,
                     const at::Tensor &steps, std::int64_t src_rows,
                     std::int64_t src_steps) {
  const std::int64_t rows = steps.size(0);
  const std::int64_t elem = dst.size(2) * dst.size(3);
  TritonLaunchArgs args;
  args.pointer(meta).pointer(slots).pointer(steps).pointer(slots).pointer(steps)
      .integer(rows).integer(src_rows).integer(src_steps).integer(dst.size(1))
      .constexpr_int(1).constexpr_int(12).constexpr_int(kBlock);
  kernels.launch_triton("_fused_conv_window_scatter_multi_kernel", args,
                        options(), {u32(rows), u32(dst.size(0)), u32(cdiv(elem, kBlock))},
                        current_stream(dst.device()));
}

} // namespace

void commit_speculative_states(const MambaStatePool &pool,
                               const at::Tensor &slots,
                               const at::Tensor &steps,
                               const at::Tensor &track_slots,
                               const at::Tensor &track_steps) {
  if (!pool.speculative_reserved())
    throw std::logic_error("speculative commit without speculative state");
  const auto valid = [&](const at::Tensor &index, const at::Tensor &step) {
    return index.dim() == 1 && step.sizes() == index.sizes() &&
           index.scalar_type() == at::kInt && step.scalar_type() == at::kInt &&
           index.device() == pool.device() && step.device() == pool.device() &&
           index.size(0) <= pool.speculative_rows();
  };
  const bool track = track_slots.defined() || track_steps.defined();
  if (!valid(slots, steps) ||
      (track && (!valid(track_slots, track_steps) ||
                 track_slots.size(0) > slots.size(0)))) {
    throw std::invalid_argument("invalid speculative commit indices");
  }
  const PackageKernels &kernels = qwen_package_kernels(pool.device().index());
  const std::int64_t rows = steps.size(0);
  const at::Tensor &dst = pool.packed_gdn_temporal();

  if (pool.verify_tuples_reserved()) {
    // The lossless tuple verify: replay each row's accepted state from its
    // pre-verify slot state (verify ran without a state update). The in-place
    // replay overwrites the working slot, so the checkpoint replay, which
    // reads the same slot, runs first. Request i reads tuple row i.
    const auto &tuples = pool.packed_gdn_verify_tuples();
    const at::Tensor tuple_rows = at::arange(rows, steps.options().dtype(at::kLong));
    if (track) {
      const std::int64_t n = track_slots.size(0);
      replay_gdn_verify_tuples(kernels, dst, tuples, slots.slice(0, 0, n),
                               tuple_rows.slice(0, 0, n), track_steps, track_slots);
    }
    replay_gdn_verify_tuples(kernels, dst, tuples, slots, tuple_rows, steps);
  } else {
    // fused_mamba_state_scatter_with_mask(temporal, intermediate_ssm, ...):
    // dst[l, slots[i]] = src[l, i, steps[i]].
    const at::Tensor &src = pool.packed_gdn_intermediate_temporal();
    const std::int64_t elem = dst.numel() / (dst.size(0) * dst.size(1));
    const auto scatter = [&](const at::Tensor &index, const at::Tensor &step) {
      const std::int64_t n = step.size(0);
      // Request i reads scratch row i.
      const at::Tensor src_rows = at::arange(n, step.options());
      TritonLaunchArgs args;
      args.pointer(src).pointer(dst).pointer(index).pointer(step).pointer(src_rows)
          .constexpr_int(elem)
          .integer(src.stride(0)).integer(src.stride(1)).integer(src.stride(2))
          .integer(dst.stride(0)).integer(dst.stride(1))
          .integer(src.size(1)).integer(src.size(2)).integer(dst.size(1))
          .constexpr_int(kBlock);
      kernels.launch_triton("_fused_mamba_state_scatter_with_mask_kernel", args,
                            options(),
                            {u32(n), u32(dst.size(0)), u32(cdiv(elem, kBlock))},
                            current_stream(dst.device()));
    };
    scatter(slots, steps);
    if (track) scatter(track_slots, track_steps);
  }

  const auto windows = [&](const at::Tensor &index, const at::Tensor &step) {
    const at::Tensor &gdn = pool.packed_gdn_convolution();
    scatter_windows(
        kernels,
        window_meta(gdn, pool.packed_gdn_intermediate_convolution_windows()), gdn,
        index, step, pool.speculative_rows(), pool.speculative_steps());
    const at::Tensor &ple = pool.packed_ple_convolution();
    if (ple.defined())
      scatter_windows(
          kernels,
          window_meta(ple, pool.packed_ple_intermediate_convolution_windows()),
          ple, index, step, pool.speculative_rows(), pool.speculative_steps());
  };
  windows(slots, steps);
  if (track) windows(track_slots, track_steps);
}

} // namespace qvac_grid
