// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: the grouped MoE dispatch's route permutation in one
// launch.
//
// The grouped dispatch sorts the local expert ID of every routed slot and
// hands the sorted IDs and their source order to moe_permute_prepare
// (moe/moe_permute_prepare.cu), which writes the expert offsets and each
// slot's destination row. Only those two outputs are read afterwards. A
// decode batch has a few thousand slots, for which that sort is a stable
// block radix sort, so the destination of slot i is
//
//   #{j : id_j < id_i} + #{j < i : id_j == id_i} - #{j : id_j < 0}
//
// This kernel counts it directly in one CTA: a warp owns 32 consecutive
// slots, matches equal IDs within the warp (the slot's rank within its chunk
// and the chunk's count per expert), then prefix-sums the counts over chunks
// and over experts. `offsets` and `src2dst` are bit-identical to the sort
// plus moe_permute_prepare (tests/kernels/route_permute_prepare_bitwise.cpp).
// Inactive slots are those with a negative ID; they share one bucket and
// keep negative destinations.
//
//
// The mapped entry also takes over the two steps in front of the sort: the
// gather of each global expert ID through the rank's table (ATen indexing,
// where a negative ID counts from the table's end, so -1 reads the trailing
// -1 sentinel), and the routed scaling of the float32 route weights (one
// multiply each). Both equal the ATen results bit for bit.
//
// Two instantiations: up to 64 local experts and 4096 slots (one byte per
// bucket), and up to 256 local experts and 2048 slots (two bytes per bucket,
// within the 48 KB of static shared memory).
//
// It must be re-derived when moe_permute_prepare.cu changes.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

#include <type_traits>

namespace sglang::qvac_grid {

struct RoutePermutePrepareParams {
  const int32_t* ids;  // [numel], a local expert ID or a negative value
  int32_t* offsets;    // [num_experts + 1]
  int32_t* src2dst;    // [numel]
  uint32_t numel;
  uint32_t num_experts;
  // Mapped entry: `ids` are global IDs gathered through `table`; `scaled`
  // receives `weights * scale`. Null: `ids` are local, no weights.
  const int32_t* table;
  uint32_t table_size;
  const float* weights;
  float* scaled;
  float scale;
};

// The slot capacity of the instantiation for at most kMaxExperts experts.
template <uint32_t kMaxExperts>
inline constexpr uint32_t kRoutePermuteMaxSlots = kMaxExperts <= 64 ? 4096 : 2048;

template <bool kUsePDL, uint32_t kMaxExperts>
__global__ __launch_bounds__(1024) void route_permute_prepare_kernel(
    const RoutePermutePrepareParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kThreads = 1024;
  constexpr uint32_t kMaxSlots = kRoutePermuteMaxSlots<kMaxExperts>;
  constexpr uint32_t kMaxChunks = kMaxSlots / kWarpThreads;
  // Bucket 0: inactive; 1 + e: expert e; the last: IDs past the experts.
  constexpr uint32_t kMaxBuckets = kMaxExperts + 2;
  using Bucket = std::conditional_t<(kMaxBuckets <= 256), uint8_t, uint16_t>;
  static_assert(kMaxBuckets <= kThreads, "one thread per bucket scans the chunks");
  // Per chunk and bucket: the count, then the count of earlier chunks.
  __shared__ uint16_t before[kMaxChunks * kMaxBuckets];
  __shared__ uint16_t start[kMaxBuckets];
  __shared__ uint8_t rank[kMaxSlots];
  __shared__ Bucket bucket[kMaxSlots];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % kWarpThreads;
  const uint32_t warp = tid / kWarpThreads;
  const uint32_t numel = params.numel;
  const uint32_t experts = params.num_experts;
  const uint32_t buckets = experts + 2;
  const uint32_t chunks = (numel + kWarpThreads - 1) / kWarpThreads;

  for (uint32_t k = tid; k < chunks * kMaxBuckets; k += kThreads) {
    before[k] = 0;
  }
  PDLWaitPrimary<kUsePDL>();
  __syncthreads();

  for (uint32_t chunk = warp; chunk < chunks; chunk += kThreads / kWarpThreads) {
    const uint32_t slot = chunk * kWarpThreads + lane;
    const bool live = slot < numel;
    int32_t id = live ? params.ids[slot] : -1;
    if (live && params.table != nullptr) {
      const int64_t at = id < 0 ? static_cast<int64_t>(id) + params.table_size : id;
      id = at >= 0 && at < static_cast<int64_t>(params.table_size) ? params.table[at] : -1;
    }
    // Lanes past the last slot match only each other.
    const uint32_t b = !live ? buckets : id < 0 ? 0u : static_cast<uint32_t>(id) < experts ? id + 1u : experts + 1u;
    const uint32_t same = __match_any_sync(0xffffffffu, b);
    const uint32_t earlier = same & ((1u << lane) - 1u);
    if (live) {
      rank[slot] = static_cast<uint8_t>(__popc(earlier));
      bucket[slot] = static_cast<Bucket>(b);
      if (earlier == 0) {
        before[chunk * kMaxBuckets + b] = static_cast<uint16_t>(__popc(same));
      }
    }
  }
  __syncthreads();

  if (tid < buckets) {
    uint32_t run = 0;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
      const uint32_t count = before[chunk * kMaxBuckets + tid];
      before[chunk * kMaxBuckets + tid] = static_cast<uint16_t>(run);
      run += count;
    }
    start[tid] = static_cast<uint16_t>(run);
  }
  __syncthreads();
  if (tid == 0) {
    uint32_t run = 0;
    for (uint32_t b = 0; b < buckets; ++b) {
      const uint32_t count = start[b];
      start[b] = static_cast<uint16_t>(run);
      run += count;
    }
  }
  __syncthreads();

  // start[1] counts the inactive slots: moe_permute_prepare's neg_count.
  const int32_t inactive = start[1];
  for (uint32_t e = tid; e <= experts; e += kThreads) {
    params.offsets[e] = (e < experts ? static_cast<int32_t>(start[e + 1]) : static_cast<int32_t>(numel)) - inactive;
  }
  for (uint32_t slot = tid; slot < numel; slot += kThreads) {
    const uint32_t b = bucket[slot];
    params.src2dst[slot] =
        static_cast<int32_t>(start[b] + before[(slot / kWarpThreads) * kMaxBuckets + b] + rank[slot]) - inactive;
  }
  if (params.weights != nullptr) {
    for (uint32_t slot = tid; slot < numel; slot += kThreads) {
      params.scaled[slot] = params.weights[slot] * params.scale;
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <bool kUsePDL, uint32_t kMaxExperts = 64>
struct RoutePermutePrepare {
  static constexpr uint32_t kMaxSlots = kRoutePermuteMaxSlots<kMaxExperts>;
  static constexpr auto kernel = route_permute_prepare_kernel<kUsePDL, kMaxExperts>;

  /**
   * \param ids         int32 [numel], numel <= kMaxSlots: local expert IDs, negative = inactive
   * \param offsets     int32 [num_experts + 1], num_experts <= kMaxExperts
   * \param src2dst     int32 [numel]
   * \param num_experts local expert count
   */
  static void run(const tvm::ffi::TensorView ids, const tvm::ffi::TensorView offsets,
                  const tvm::ffi::TensorView src2dst, const int64_t num_experts) {
    using namespace host;
    auto N = SymbolicSize{"num_slots"};
    auto E = SymbolicSize{"num_offsets"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids).verify(src2dst);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(offsets);
    const auto numel = N.unwrap();
    CHECK_HOST(numel > 0 && numel <= static_cast<int64_t>(kMaxSlots)) << numel;
    CHECK_HOST(num_experts > 0 && num_experts <= static_cast<int64_t>(kMaxExperts)) << num_experts;
    CHECK_HOST(E.unwrap() == num_experts + 1) << E.unwrap();
    const auto params = RoutePermutePrepareParams{
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .offsets = static_cast<int32_t*>(offsets.data_ptr()),
        .src2dst = static_cast<int32_t*>(src2dst.data_ptr()),
        .numel = static_cast<uint32_t>(numel),
        .num_experts = static_cast<uint32_t>(num_experts),
        .table = nullptr,
        .table_size = 0,
        .weights = nullptr,
        .scaled = nullptr,
        .scale = 1.0f,
    };
    LaunchKernel(1, 1024, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }

  /**
   * \param ids         int32 [numel], numel <= kMaxSlots: global expert IDs, -1 = inactive
   * \param table       int32 [T]: global ID -> local ID or -1, with a trailing -1 entry
   * \param weights     float32 [numel]: route weights
   * \param scaled      float32 [numel]: receives weights * scale
   * \param offsets     int32 [num_experts + 1], num_experts <= kMaxExperts
   * \param src2dst     int32 [numel]
   * \param num_experts local expert count
   * \param scale       routed scaling factor
   */
  static void run_mapped(const tvm::ffi::TensorView ids, const tvm::ffi::TensorView table,
                         const tvm::ffi::TensorView weights, const tvm::ffi::TensorView scaled,
                         const tvm::ffi::TensorView offsets, const tvm::ffi::TensorView src2dst,
                         const int64_t num_experts, const double scale) {
    using namespace host;
    auto N = SymbolicSize{"num_slots"};
    auto E = SymbolicSize{"num_offsets"};
    auto T = SymbolicSize{"table_size"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(ids).verify(src2dst);
    TensorMatcher({N}).with_dtype<float>().with_device(device).verify(weights).verify(scaled);
    TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(offsets);
    TensorMatcher({T}).with_dtype<int32_t>().with_device(device).verify(table);
    const auto numel = N.unwrap();
    CHECK_HOST(numel > 0 && numel <= static_cast<int64_t>(kMaxSlots)) << numel;
    CHECK_HOST(num_experts > 0 && num_experts <= static_cast<int64_t>(kMaxExperts)) << num_experts;
    CHECK_HOST(E.unwrap() == num_experts + 1) << E.unwrap();
    CHECK_HOST(T.unwrap() > 0 && T.unwrap() <= INT32_MAX) << T.unwrap();
    const auto params = RoutePermutePrepareParams{
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .offsets = static_cast<int32_t*>(offsets.data_ptr()),
        .src2dst = static_cast<int32_t*>(src2dst.data_ptr()),
        .numel = static_cast<uint32_t>(numel),
        .num_experts = static_cast<uint32_t>(num_experts),
        .table = static_cast<const int32_t*>(table.data_ptr()),
        .table_size = static_cast<uint32_t>(T.unwrap()),
        .weights = static_cast<const float*>(weights.data_ptr()),
        .scaled = static_cast<float*>(scaled.data_ptr()),
        .scale = static_cast<float>(scale),
    };
    LaunchKernel(1, 1024, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang::qvac_grid
