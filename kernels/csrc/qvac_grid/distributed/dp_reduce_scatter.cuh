// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: the reduce-scatter half of the custom all-reduce's
// 2shot_pull (distributed/custom_all_reduce.cuh), for an attention-DP MoE
// return.
//
// Under attention DP with MAX_LEN padding, the TP-sharded MoE output of all
// gathered rows is summed over the TP group and each rank keeps only its own
// slot (a TP all-reduce, then a DP scatter). The 2shot_pull already reduces
// each rank's equal share of the buffer on that rank (vector slice
// `rank * avg + min(rank, rem)`, which for equal MAX_LEN slots is exactly the
// rank's rows), then broadcasts it to every rank; the caller copies the whole
// result out and scatters its slot. This kernel runs only the first half: the
// same slice, the same `load_reduce` of the same implementation (multicast
// `ld_reduce` or the in-order `reduce_vec` over the staged workspaces), stored
// straight into this rank's output. Every output bit equals the all-reduce
// result's slot (tests/runtime/dp_row_transport_process_smoke.cpp).
//
// The input is staged into the pull workspace exactly as the eager 2shot_pull
// stages it; with no store to peers, both barriers are relaxed, as in the
// 1shot_pull. It must be re-derived when custom_all_reduce.cuh's 2shot_pull
// changes.
#pragma once
#include "distributed/custom_all_reduce.cuh"

namespace sglang::qvac_grid {

template <typename Impl, typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void dp_reduce_scatter_2shot_pull_kernel(
    const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  // The 2shot_pull's per-rank slice.
  const auto num_total_vecs = params.num_vecs;
  const auto avg_vecs = num_total_vecs / kWorldSize;
  const auto rem_vecs = num_total_vecs % kWorldSize;
  const auto num_vecs = avg_vecs + (params.rank < rem_vecs ? 1 : 0);
  const auto vec_offset = params.rank * avg_vecs + min(params.rank, rem_vecs);
  const auto impl = Impl{params, vec_offset};
  PDLWaitPrimary<kUsePDL>();
  const auto barrier = distributed::Barrier<kWorldSize>{params.ws.semaphores.data(), params.rank};
  barrier.arrive_relaxed();
  __syncthreads();

  const auto num_threads = blockDim.x * gridDim.x;
  const auto global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  for (auto vid = global_tid; vid < num_vecs; vid += num_threads) {
    vec_t vec;
    impl.load_reduce(vec, vid);
    vec.store(params.output, vid);
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  // Peers read this rank's staged slice until they arrive here.
  barrier.arrive_relaxed();
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct DpReduceScatter {
  using Tensor = tvm::ffi::Tensor;
  using vec_t = device::AlignedVector<packed_t<T>, 16 / (sizeof(T) * 2)>;

  // The address of this rank's staging memory for an `nbytes` input.
  static int64_t stage(const host::distributed::CommunicatorRef comm_ref, const int64_t nbytes) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(nbytes > 0 && nbytes % 16 == 0) << nbytes;
    const auto& pull = comm.get_pull_obj();
    return static_cast<int64_t>(reinterpret_cast<intptr_t>(pull.get_workspace<kWorldSize>(nbytes).workspaces[pull.rank]));
  }

  // `in`: this rank's [world * rows, H] partial sums, or the same already in
  // `stage`; `out`: [rows, H], this
  // rank's slot of their sum. `use_multicast` must be what the group's
  // all-reduce would pick for `in` (multicast 2shot_pull, or the staged
  // in-order 2shot_pull).
  static void run(const host::distributed::CommunicatorRef comm_ref, const Tensor in, const Tensor out,
                  const bool use_multicast) {
    using namespace host;
    const auto& comm = *comm_ref.get();
    CHECK_HOST(comm.get_world_size() == kWorldSize) << comm.get_world_size();
    CHECK_HOST(in.IsContiguous() && out.IsContiguous() && is_type<T>(in.dtype()) && is_type<T>(out.dtype()));
    CHECK_HOST(in.device().device_type == kDLGPU && out.device().device_type == kDLGPU);
    const auto num_elems_int64 = in.numel();
    const auto num_elems = static_cast<uint32_t>(num_elems_int64);
    const auto nbytes = static_cast<int64_t>(num_elems_int64 * sizeof(T));
    CHECK_HOST(static_cast<int64_t>(num_elems) == num_elems_int64) << num_elems_int64;
    CHECK_HOST(reinterpret_cast<intptr_t>(in.data_ptr()) % 16 == 0 && nbytes % 16 == 0);
    CHECK_HOST(reinterpret_cast<intptr_t>(out.data_ptr()) % 16 == 0);
    const auto num_vecs = static_cast<uint32_t>(num_elems / (16 / sizeof(T)));
    // Equal slots only: the 2shot_pull slice of this rank is its rows.
    CHECK_HOST(num_vecs % kWorldSize == 0 && out.numel() * kWorldSize == num_elems_int64)
        << "reduce-scatter needs equal per-rank slots: " << num_elems_int64 << " elements over "
        << kWorldSize << " ranks into " << out.numel();
    const auto stream = LaunchKernel::resolve_device(in.device());

    const auto& pull = comm.get_pull_obj();
    const auto params = AllReducePullParams<kWorldSize>{
        .output = out.data_ptr(),
        .num_vecs = num_vecs,
        .rank = pull.rank,
        .graph_params = nullptr,
        .ws = pull.get_workspace<kWorldSize>(nbytes),
    };
    const auto& ws = params.ws;
    CHECK_HOST(!use_multicast || ws.mc_workspace != nullptr) << "multicast needs a plane with an mc workspace";

    // The eager 2shot_pull's staging copy.
    const auto local_workspace = ws.workspaces[pull.rank];
    if (in.data_ptr() == static_cast<const void*>(local_workspace)) {
      // Already staged.
    } else if constexpr (SGL_ARCH_HOPPER_OR_GREATER) {
      constexpr int64_t threshold_MB = SGL_ARCH_BLACKWELL_OR_GREATER ? 1024 : 8;
      if (nbytes % device::kMaxVecBytes == 0 && nbytes <= threshold_MB * 1024 * 1024) {
        const uint32_t num_copy_vecs = nbytes / device::kMaxVecBytes;
        const uint32_t num_copy_threads = 128u;
        LaunchKernel(div_ceil(num_copy_vecs, num_copy_threads), num_copy_threads, stream)
            .enable_pdl(kUsePDL)(memcpy_kernel<device::kMaxVecBytes>, local_workspace, in.data_ptr(), num_copy_vecs);
      } else {
        CHECK_CUDA(cudaMemcpyAsync(local_workspace, in.data_ptr(), nbytes, cudaMemcpyDeviceToDevice, stream));
      }
    } else {
      CHECK_CUDA(cudaMemcpyAsync(local_workspace, in.data_ptr(), nbytes, cudaMemcpyDeviceToDevice, stream));
    }

    const uint32_t avg_vecs = div_ceil(num_vecs, kWorldSize);
    using LS = LoadStoreImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    using MC = MultiCastImpl<vec_t, kWorldSize, /*kUseGraph=*/false>;
    if (use_multicast) {
      // The 2shot_pull's multicast launch width.
      constexpr uint32_t kMulticastNumThreads = 512u;
      LaunchKernel(comm.get_pull_multicast_blocks(), kMulticastNumThreads, stream)
          .enable_pdl(kUsePDL)(dp_reduce_scatter_2shot_pull_kernel<MC, T, kWorldSize, kUsePDL>, params);
    } else {
      LaunchKernel(comm.get_pull_blocks(), choose_block_size(avg_vecs), stream)
          .enable_pdl(kUsePDL)(dp_reduce_scatter_2shot_pull_kernel<LS, T, kWorldSize, kUsePDL>, params);
    }
  }
};

}  // namespace sglang::qvac_grid
