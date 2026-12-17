// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: a reduce-scatter over the custom all-reduce's pull plane
// (distributed/custom_all_reduce.cuh) that adds in the order of a ring
// reduce-scatter, for an expert-parallel MoE return.
//
// A ring reduce-scatter builds destination rank d's slot by passing a running
// sum around the ring: it starts as rank d+1's partial, every next rank adds
// its own partial and rounds to the element type, and rank d adds last. Here
// every rank stages its input into the pull workspace as the eager 2shot_pull
// does, then reads its own slot of every peer's staged input and folds the
// partials in that same order with one element-type rounding per add.
// Each rank needs one launch after its staging copy and waits only for the
// peers' copies, where the ring needs world-size dependent hops. Every output
// bit equals the ring collective's when its ring visits the ranks in order
// (tests/runtime/dp_row_transport_process_smoke.cpp; the runtime checks the
// order once per group before it takes this path).
//
// `out` may be this rank's slot of `in`: the input is read only by the
// staging copy, which completes before the first store.
//
// A caller that produces the partials can write them straight into this
// rank's staging memory (`stage`) and pass that memory as `in`: the staging
// copy is then skipped, and `out` must be other memory (peers read the stage
// until this rank's kernel ends).
#pragma once
#include "distributed/custom_all_reduce.cuh"

namespace sglang::qvac_grid {

// The ring's fold over `vec[0..M)`: partial sums are rounded to the packed
// element type after every add.
template <typename T2, size_t N, size_t M>
SGL_DEVICE auto ring_reduce_vec(device::AlignedVector<T2, N> (&vec)[M]) -> device::AlignedVector<T2, N> {
  using namespace device;
  static_assert(DTypeTrait<T2>::kVecSize == 2 && M > 1);
  AlignedVector<T2, N> out;
#pragma unroll
  for (size_t j = 0; j < N; ++j) {
    T2 acc = vec[0][j];
#pragma unroll
    for (size_t i = 1; i < M; ++i) {
      const auto a = cast<fp32x2_t>(acc);
      const auto b = cast<fp32x2_t>(vec[i][j]);
      acc = cast<T2>(fp32x2_t{a.x + b.x, a.y + b.y});
    }
    out[j] = acc;
  }
  return out;
}

// Peer slices in ring order after this rank: rank + 1, ..., rank + world.
template <typename V, uint32_t kWorldSize>
struct RingLoadImpl {
  SGL_DEVICE RingLoadImpl(const AllReducePullParams<kWorldSize>& params, uint32_t vec_offset) {
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      m_data[i] = reinterpret_cast<V*>(params.ws.workspaces[(params.rank + 1 + i) % kWorldSize]) + vec_offset;
    }
  }

  SGL_DEVICE void load_reduce(V& vec, uint32_t vid) const {
    V vecs[kWorldSize];
#pragma unroll
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      vecs[i].load(m_data[i], vid);
    }
    vec = ring_reduce_vec(vecs);
  }

 private:
  V* m_data[kWorldSize];
};

template <typename T, uint32_t kWorldSize, bool kUsePDL>
ALL_REDUCE_KERNEL void dp_ring_reduce_scatter_kernel(
    const __grid_constant__ AllReducePullParams<kWorldSize> params) {
  using namespace device;
  constexpr uint32_t kVecSize = 16 / (sizeof(T) * 2);
  using vec_t = AlignedVector<packed_t<T>, kVecSize>;
  // Equal slots: this rank's rows start at rank * num_vecs / world.
  const auto num_vecs = params.num_vecs / kWorldSize;
  const auto impl = RingLoadImpl<vec_t, kWorldSize>{params, params.rank * num_vecs};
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
  // Peers read this rank's staged slices until they arrive here.
  barrier.arrive_relaxed();
}

template <typename T, uint32_t kWorldSize, bool kUsePDL>
struct DpRingReduceScatter {
  using Tensor = tvm::ffi::Tensor;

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
  // `stage`; `out`: [rows, H], this rank's slot of their ring-ordered sum.
  static void run(const host::distributed::CommunicatorRef comm_ref, const Tensor in, const Tensor out) {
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

    // The eager 2shot_pull's staging copy, unless the partials are staged.
    const auto local_workspace = params.ws.workspaces[pull.rank];
    if (in.data_ptr() == static_cast<const void*>(local_workspace)) {
      const auto begin = reinterpret_cast<intptr_t>(local_workspace), dst = reinterpret_cast<intptr_t>(out.data_ptr());
      CHECK_HOST(dst + static_cast<intptr_t>(out.numel() * sizeof(T)) <= begin || dst >= begin + nbytes)
          << "a staged reduce-scatter cannot return into its stage";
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

    LaunchKernel(comm.get_pull_blocks(), choose_block_size(num_vecs / kWorldSize), stream)
        .enable_pdl(kUsePDL)(dp_ring_reduce_scatter_kernel<T, kWorldSize, kUsePDL>, params);
  }
};

}  // namespace sglang::qvac_grid
