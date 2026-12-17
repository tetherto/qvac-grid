// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: the NVLink pull all-gather (distributed/nvlink_comm.cuh)
// for rows held as four columns (a quantized MoE row's values and scales, its
// experts' ids and weights). Each rank multicasts its part of every column to
// the column's place in the symmetric output, so nothing is packed into rows
// before the exchange or taken apart after it. Pure data movement.
//
// Output: the columns one after another, each [world * rows, column], ranks in
// order. One column may instead come and go by group, [column, rows] to
// [column, world * rows]: the layout the FP8 experts take their scales in.
#pragma once
#include "distributed/custom_all_reduce.cuh"

namespace sglang::qvac_grid {
namespace column_gather {
constexpr uint32_t kColumns = 4;
constexpr uint32_t kThreads = 512;
constexpr uint32_t kUnroll = 4;
using word_t = device::AlignedVector<uint32_t, 4>;
}  // namespace column_gather

struct ColumnGatherParams {
  const void* columns[column_gather::kColumns];
  uint32_t begin[column_gather::kColumns + 1];  // each column's first word among this rank's
  uint32_t shift[column_gather::kColumns];      // from such a word to its place in the output
  uint32_t run[column_gather::kColumns];        // words that stay adjacent in the output
  uint8_t* output_mc;
  device::distributed::Semaphore* sem_local;
  device::distributed::Semaphore* sem_mc;
  uint32_t world_size;
};

template <bool kUsePDL>
__global__ __launch_bounds__(column_gather::kThreads, 1) void dp_column_gather_kernel(
    const __grid_constant__ ColumnGatherParams params) {
  using namespace device;
  using namespace column_gather;
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::McBarrier{params.sem_local, params.sem_mc, params.world_size};
  barrier.arrive_relaxed();
  __syncthreads();

  const uint32_t warp = blockIdx.x + gridDim.x * (threadIdx.x / 32);
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t stride = gridDim.x * (kThreads / 32) * kUnroll * 32;
  for (uint32_t base = warp * kUnroll * 32 + lane; base < params.begin[kColumns]; base += stride) {
    word_t words[kUnroll];
    uint32_t to[kUnroll];
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      const auto word = base + i * 32;
      if (word >= params.begin[kColumns]) continue;
      uint32_t c = 0;
      while (word >= params.begin[c + 1]) ++c;
      words[i].load(reinterpret_cast<const word_t*>(params.columns[c]), word - params.begin[c]);
      // Each further run starts past the other ranks' parts of the one before.
      const auto run = (word - params.begin[c]) / params.run[c];
      to[i] = word + params.shift[c] + run * params.run[c] * (params.world_size - 1);
    }
#pragma unroll
    for (uint32_t i = 0; i < kUnroll; ++i) {
      if (base + i * 32 < params.begin[kColumns]) ptx::st_multimem_16B(words[i], params.output_mc, to[i]);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  barrier.arrive_rel_acq();
}

template <bool kUsePDL>
struct DpColumnGather {
  using Tensor = tvm::ffi::Tensor;

  // Each column: [rows, k] with contiguous rows of a multiple of 16 bytes;
  // `rows` is the same on every rank. `output_mc`: the multicast address of a
  // symmetric buffer of `output_bytes`. `by_group`: the column held as
  // [k, rows], its k runs of a multiple of 16 bytes, or -1 for none; every
  // rank must pass the same.
  static void run(const host::distributed::CommunicatorRef comm_ref, const Tensor a, const Tensor b, const Tensor c,
                  const Tensor d, const int64_t output_mc, const int64_t output_bytes, const int64_t by_group) {
    using namespace host;
    using namespace column_gather;
    const auto& pull = comm_ref->get_pull_obj();
    CHECK_HOST(pull.mc_semaphore != nullptr && output_mc != 0 && output_mc % 16 == 0 && by_group >= -1 && by_group < kColumns);
    const Tensor columns[kColumns] = {a, b, c, d};
    const auto rows = columns[by_group == 0 ? 1 : 0].size(0);
    if (rows == 0) return;
    const uint64_t world = pull.world_size, rank = pull.rank;
    ColumnGatherParams params{};
    uint64_t begin = 0;
    for (uint32_t i = 0; i < kColumns; ++i) {
      const auto& x = columns[i];
      const bool grouped = by_group == i;
      CHECK_HOST(x.IsContiguous() && x.ndim() == 2 && x.size(grouped ? 1 : 0) == rows &&
                 x.device().device_type == kDLGPU);
      // Bytes of a run of the grouped column, of a row of the others.
      const auto bytes = x.size(1) * static_cast<int64_t>(x.dtype().bits) * x.dtype().lanes / 8;
      CHECK_HOST(bytes > 0 && bytes % 16 == 0 && reinterpret_cast<intptr_t>(x.data_ptr()) % 16 == 0)
          << "column " << i << " needs contiguous rows (or groups) of 16-byte words";
      const uint64_t words = static_cast<uint64_t>(x.size(0)) * (bytes / 16);
      params.run[i] = static_cast<uint32_t>(grouped ? bytes / 16 : words);
      params.columns[i] = x.data_ptr();
      params.begin[i] = static_cast<uint32_t>(begin);
      params.shift[i] = static_cast<uint32_t>((world - 1) * begin + rank * params.run[i]);
      begin += words;
    }
    CHECK_HOST(begin * world * 16 <= static_cast<uint64_t>(output_bytes) && begin * world < UINT32_MAX);
    params.begin[kColumns] = static_cast<uint32_t>(begin);
    params.output_mc = reinterpret_cast<uint8_t*>(output_mc);
    params.sem_local = pull.semaphores[rank];
    params.sem_mc = pull.mc_semaphore;
    params.world_size = static_cast<uint32_t>(world);
    const uint64_t hint = std::min<uint64_t>(div_ceil<uint64_t>(128, kUnroll * world), pull.capacity);
    const auto grid = std::min<uint64_t>(hint, div_ceil<uint64_t>(begin, kUnroll * kThreads));
    LaunchKernel(static_cast<uint32_t>(grid), kThreads, LaunchKernel::resolve_device(a.device()))
        .enable_pdl(kUsePDL)(dp_column_gather_kernel<kUsePDL>, params);
  }
};

}  // namespace sglang::qvac_grid
