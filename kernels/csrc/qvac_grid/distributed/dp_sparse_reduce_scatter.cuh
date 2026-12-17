// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: a reduce-scatter over the custom all-reduce's pull plane
// (distributed/custom_all_reduce.cuh) that moves only the rows a rank
// contributed to, for an expert-parallel MoE return.
//
// Under expert parallelism a rank's partial sum of a row is zero when none of
// the row's top-k experts live there: with 8 of 288 experts over 8 ranks, about
// a third of the rows. Each rank stages its nonzero rows and stores one flag
// byte per row into the flag table of the rank that owns it (after the payload
// of the owner's pull workspace: 8 flag bytes per owned row, one per peer). The
// owner then reads its flags from its own memory and only the flagged rows from
// its peers. Nothing depends on counts known to the host, so the launches can
// be captured in a CUDA graph.
//
// With the rows' expert ids at hand (run_by_ids) there is nothing to stage or
// flag: the experts wrote their sums into the plane, and the owner reads from
// the ids which ranks hold one of a row's experts.
//
// The sum adds the ranks in rank order in fp32 and rounds once, as the
// 2shot_pull does.
#pragma once
#include "distributed/custom_all_reduce.cuh"

namespace sglang::qvac_grid {
namespace sparse_rs {
constexpr uint32_t kFlagStride = 8;   // flag bytes per owned row: one per peer
constexpr uint32_t kStageThreads = 64;
constexpr uint32_t kLaneThreads = 128;  // one row per lane
constexpr uint32_t kLanes = 8;
using stage_vec_t = device::AlignedVector<uint32_t, 8>;
}  // namespace sparse_rs

template <uint32_t kWorldSize>
struct SparseStageParams {
  const void* __restrict__ input;
  void* __restrict__ stage;  // nullptr: the input is the stage
  uint8_t* flags[kWorldSize];  // every owner's flag table
  uint32_t rank;
  uint32_t slot_rows;     // rows per owner
  uint32_t vecs_per_row;  // 32-byte vectors
};

template <uint32_t kWorldSize, bool kUsePDL>
__global__ void dp_sparse_stage_kernel(const __grid_constant__ SparseStageParams<kWorldSize> params) {
  using namespace device;
  using namespace sparse_rs;
  PDLWaitPrimary<kUsePDL>();
  const auto total = params.slot_rows * kWorldSize;
  for (uint32_t row = blockIdx.x; row < total; row += gridDim.x) {
    const auto src = reinterpret_cast<const stage_vec_t*>(params.input) +
                     static_cast<size_t>(row) * params.vecs_per_row;
    uint32_t any = 0;
    for (uint32_t i = threadIdx.x; i < params.vecs_per_row; i += blockDim.x) {
      stage_vec_t vec;
      vec.load(src, i);
#pragma unroll
      for (uint32_t j = 0; j < 8; ++j) any |= vec[j];
    }
    const bool used = __syncthreads_or(any != 0);
    if (used && params.stage != nullptr) {
      const auto dst = reinterpret_cast<stage_vec_t*>(params.stage) +
                       static_cast<size_t>(row) * params.vecs_per_row;
      for (uint32_t i = threadIdx.x; i < params.vecs_per_row; i += blockDim.x) {
        stage_vec_t vec;
        vec.load(src, i);
        vec.store(dst, i);
      }
    }
    if (threadIdx.x == 0) {
      const auto owner = row / params.slot_rows;
      params.flags[owner][static_cast<size_t>(row - owner * params.slot_rows) * kFlagStride + params.rank] = used;
    }
  }
  PDLTriggerSecondary<kUsePDL>();
}

template <uint32_t kWorldSize>
struct SparseReduceParams {
  AllReducePullParams<kWorldSize> pull;
  const uint8_t* __restrict__ flags;  // this rank's flag table
  uint32_t slot_rows;
  uint32_t vecs_per_row;  // 16-byte vectors
  const int32_t* __restrict__ ids;  // by ids: [slot_rows, topk] of this rank's slot
  uint32_t topk;
  uint32_t experts_per_rank;
};

// One bit per rank that contributed to a row: the owner, and every rank that
// holds one of its experts.
template <uint32_t kWorldSize>
__device__ __forceinline__ uint32_t sparse_rs_contributors(const SparseReduceParams<kWorldSize>& params, const uint32_t row) {
  uint32_t mask = 1u << params.pull.rank;
  const auto ids = params.ids + static_cast<size_t>(row) * params.topk;
  for (uint32_t k = 0; k < params.topk; ++k) {
    const auto owner = static_cast<uint32_t>(ids[k]) / params.experts_per_rank;
    if (owner < kWorldSize) mask |= 1u << owner;
  }
  return mask;
}

template <typename T, uint32_t kWorldSize, bool kUsePDL, bool kByIds>
ALL_REDUCE_KERNEL void dp_sparse_reduce_scatter_kernel(
    const __grid_constant__ SparseReduceParams<kWorldSize> params) {
  using namespace device;
  using namespace sparse_rs;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{params.pull.ws.semaphores.data(), params.pull.rank};
  // Acquire: the peers' flag bytes and staged rows.
  barrier.arrive_rel_acq();
  __syncthreads();

  const auto first = static_cast<size_t>(params.pull.rank) * params.slot_rows;
  const auto tid = threadIdx.x % kLaneThreads;
  for (uint32_t row = blockIdx.x * kLanes + threadIdx.x / kLaneThreads; row < params.slot_rows;
       row += gridDim.x * kLanes) {
    uint64_t flags = 0;
    uint32_t mask = 0;
    if constexpr (kByIds) {
      mask = sparse_rs_contributors(params, row);
    } else {
      flags = *reinterpret_cast<const volatile uint64_t*>(params.flags + static_cast<size_t>(row) * kFlagStride);
    }
    const auto in_base = (first + row) * params.vecs_per_row;
    const auto out = reinterpret_cast<vec_t*>(params.pull.output) + static_cast<size_t>(row) * params.vecs_per_row;
    for (uint32_t vid = tid; vid < params.vecs_per_row; vid += kLaneThreads) {
      // Every load is issued before the first add waits for one.
      vec_t vecs[kWorldSize];
#pragma unroll
      for (uint32_t i = 0; i < kWorldSize; ++i) {
        if (kByIds ? ((mask >> i) & 1) != 0 : ((flags >> (8 * i)) & 1) != 0) {
          vecs[i].load(reinterpret_cast<const vec_t*>(params.pull.ws.workspaces[i]) + in_base, vid);
        } else {
#pragma unroll
          for (uint32_t j = 0; j < kVecSize; ++j) vecs[i][j] = packed_t<T>{};
        }
      }
      vec_t sum;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        auto acc = cast<fp32x2_t>(vecs[0][j]);
#pragma unroll
        for (uint32_t i = 1; i < kWorldSize; ++i) {
          const auto add = cast<fp32x2_t>(vecs[i][j]);
          acc.x += add.x;
          acc.y += add.y;
        }
        sum[j] = cast<packed_t<T>>(acc);
      }
      sum.store(out, vid);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  // Peers read this rank's staged rows until they arrive here.
  barrier.arrive_relaxed();
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct DpSparseReduceScatter {
  using Tensor = tvm::ffi::Tensor;
  static_assert(kWorldSize > 1 && kWorldSize <= sparse_rs::kFlagStride);

  // Pull-plane bytes for an input of `nbytes` in `rows` rows: the payload and
  // this rank's flag table.
  static int64_t workspace_bytes(const int64_t nbytes, const int64_t rows) {
    return nbytes + rows / kWorldSize * sparse_rs::kFlagStride;
  }

  // `in`: this rank's [world * rows, H] partial sums; `out`: [rows, H], this
  // rank's slot of their sum.
  static void run(const host::distributed::CommunicatorRef comm_ref, const Tensor in, const Tensor out) {
    using namespace host;
    using namespace sparse_rs;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && out.IsContiguous() && is_type<T>(in.dtype()) && is_type<T>(out.dtype()));
    CHECK_HOST(in.device().device_type == kDLGPU && out.device().device_type == kDLGPU);
    CHECK_HOST(in.ndim() == 2 && out.ndim() == 2 && in.size(1) == out.size(1) &&
               in.size(0) == out.size(0) * static_cast<int64_t>(kWorldSize) && out.size(0) > 0)
        << "sparse reduce-scatter needs equal per-rank slots";
    const int64_t total = in.size(0), row_bytes = in.size(1) * static_cast<int64_t>(sizeof(T));
    CHECK_HOST(row_bytes % static_cast<int64_t>(sizeof(stage_vec_t)) == 0) << row_bytes;
    CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % sizeof(stage_vec_t) == 0);
    CHECK_HOST(reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0);
    CHECK_HOST(total <= INT32_MAX) << total;
    const int64_t nbytes = total * row_bytes;
    const auto stream = LaunchKernel::resolve_device(in.device());

    const auto& pull = comm.get_pull_obj();
    const auto ws = pull.get_workspace<kWorldSize>(workspace_bytes(nbytes, total));
    const auto slot_rows = static_cast<uint32_t>(out.size(0));
    void* const local = ws.workspaces[pull.rank];
    const bool staged = in.data_ptr() == static_cast<const void*>(local);

    SparseStageParams<kWorldSize> stage{};
    stage.input = in.data_ptr();
    stage.stage = staged ? nullptr : local;
    for (uint32_t i = 0; i < kWorldSize; ++i)
      stage.flags[i] = reinterpret_cast<uint8_t*>(ws.workspaces[i]) + nbytes;
    stage.rank = pull.rank;
    stage.slot_rows = slot_rows;
    stage.vecs_per_row = static_cast<uint32_t>(row_bytes / static_cast<int64_t>(sizeof(stage_vec_t)));
    const uint32_t resident = static_cast<uint32_t>(comm.get_pull_blocks()) * 16u;
    LaunchKernel(std::min<uint32_t>(static_cast<uint32_t>(total), resident), kStageThreads, stream)
        .enable_pdl(kUsePDL)(dp_sparse_stage_kernel<kWorldSize, kUsePDL>, stage);

    SparseReduceParams<kWorldSize> reduce{
        .pull = {.output = out.data_ptr(),
                 .num_vecs = static_cast<uint32_t>(nbytes / 16),
                 .rank = static_cast<uint32_t>(pull.rank),
                 .graph_params = nullptr,
                 .ws = ws},
        .flags = reinterpret_cast<const uint8_t*>(local) + nbytes,
        .slot_rows = slot_rows,
        .vecs_per_row = static_cast<uint32_t>(row_bytes / 16),
    };
    LaunchKernel(comm.get_pull_blocks(), kLaneThreads * kLanes, stream)
        .enable_pdl(kUsePDL)(dp_sparse_reduce_scatter_kernel<T, kWorldSize, kUsePDL, false>, reduce);
  }

  // The same sum for an `in` the caller wrote into this rank's staging memory
  // (DpReduceScatter::stage). `ids`: the experts of this rank's own rows,
  // [rows, topk] int32; rank r holds [r, r + 1) * experts_per_rank. A row a
  // rank holds no expert of must be zero there, but for the rank's own rows.
  static void run_by_ids(const host::distributed::CommunicatorRef comm_ref, const Tensor in, const Tensor out,
                         const Tensor ids, const int64_t experts_per_rank) {
    using namespace host;
    using namespace sparse_rs;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && out.IsContiguous() && is_type<T>(in.dtype()) && is_type<T>(out.dtype()));
    CHECK_HOST(in.device().device_type == kDLGPU && out.device().device_type == kDLGPU);
    CHECK_HOST(in.ndim() == 2 && out.ndim() == 2 && in.size(1) == out.size(1) &&
               in.size(0) == out.size(0) * static_cast<int64_t>(kWorldSize) && out.size(0) > 0)
        << "sparse reduce-scatter needs equal per-rank slots";
    CHECK_HOST(ids.IsContiguous() && is_type<int32_t>(ids.dtype()) && ids.ndim() == 2 && ids.size(0) == out.size(0) &&
               ids.size(1) > 0 && experts_per_rank > 0);
    const int64_t row_bytes = in.size(1) * static_cast<int64_t>(sizeof(T));
    CHECK_HOST(row_bytes % 16 == 0 && reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0);
    const int64_t nbytes = in.size(0) * row_bytes;
    const auto& pull = comm.get_pull_obj();
    const auto ws = pull.get_workspace<kWorldSize>(nbytes);
    CHECK_HOST(in.data_ptr() == static_cast<const void*>(ws.workspaces[pull.rank])) << "the input is not staged";
    SparseReduceParams<kWorldSize> reduce{
        .pull = {.output = out.data_ptr(),
                 .num_vecs = static_cast<uint32_t>(nbytes / 16),
                 .rank = static_cast<uint32_t>(pull.rank),
                 .graph_params = nullptr,
                 .ws = ws},
        .flags = nullptr,
        .slot_rows = static_cast<uint32_t>(out.size(0)),
        .vecs_per_row = static_cast<uint32_t>(row_bytes / 16),
        .ids = static_cast<const int32_t*>(ids.data_ptr()),
        .topk = static_cast<uint32_t>(ids.size(1)),
        .experts_per_rank = static_cast<uint32_t>(experts_per_rank),
    };
    LaunchKernel(comm.get_pull_blocks(), kLaneThreads * kLanes, LaunchKernel::resolve_device(in.device()))
        .enable_pdl(kUsePDL)(dp_sparse_reduce_scatter_kernel<T, kWorldSize, kUsePDL, true>, reduce);
  }
};

}  // namespace sglang::qvac_grid
