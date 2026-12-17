// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: small-M BF16 linear y[M, N] = x[M, K] W[N, K]^T with the
// accumulation order of a single-pass tensor-op GEMM.
//
// Each output element is one FP32 accumulator updated by mma.sync m16n8k16
// over the K blocks 0, 16, 32, ... in order, starting from zero, and rounded
// to BF16 once (alpha 1, beta 0). That is the arithmetic of the single-pass
// (no split-K, no sliced-K) cuBLAS kernels F.linear runs for some small-M
// shapes, for example the 16x16 WMMA kernel cuBLAS 13 picks on SM120 for
// N = 96 or 48, K = 5120 and a few rows: same instruction, same operands per
// K block, same order, so the outputs are bit-identical. Those kernels wait
// on one global load round trip per K block; this one streams W and x through
// a kStages-deep cp.async ring of kBlockK-wide stages, so it stays short next
// to a bandwidth-bound GEMM on another stream. Which shapes run it is package
// data: tools/aot/tune_identical_tactics.py records an (M, N, K) only where
// its output equals F.linear's on that GPU and cuBLAS release.
//
// Layout: one warp (block) per 8 output columns. Shared memory per stage holds
// the warp's 8 W rows (the MMA's B operand) and the M <= 8 x rows (its A
// operand, rows 8..15 zero), each row padded by 16 bytes so the fragment
// loads hit 32 distinct banks.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstddef>
#include <cstdint>

namespace sglang::qvac_grid {

namespace bf16_sequential_k {

__device__ __forceinline__ void mma_m16n8k16(float* d, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void cp_async_16(void* shared, const void* global) {
  const auto address = static_cast<uint32_t>(__cvta_generic_to_shared(shared));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(address), "l"(global));
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(kPending));
}

template <int kBlockK>
struct Layout {
  static constexpr int kStride = kBlockK + 8;  // elements per shared row
  static constexpr int kStage = 16 * kStride;  // 8 W rows, then 8 x rows
  static constexpr int kChunks = kBlockK / 8;  // 16-byte copies per row and stage
};

template <int kStages, int kBlockK>
__global__ void __launch_bounds__(32) bf16_sequential_k_gemm_kernel(
    const bf16_t* __restrict__ x, const bf16_t* __restrict__ w, bf16_t* __restrict__ y,
    int M, int N, int64_t K) {
  using L = Layout<kBlockK>;
  static_assert(kStages >= 2 && kBlockK % 16 == 0, "bad sequential-K GEMM configuration");
  extern __shared__ __align__(16) unsigned char shared_bytes[];
  bf16_t* shared = reinterpret_cast<bf16_t*>(shared_bytes);
  const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
  const int n0 = blockIdx.x * 8;
  const int stages = static_cast<int>(K / kBlockK);
  const bf16_t* w_tile = w + static_cast<int64_t>(n0) * K;

  // Stage s of the ring: K columns [s kBlockK, (s + 1) kBlockK) of the tile's
  // W rows and of the x rows. One commit group per stage, empty past the end,
  // so wait_group counts stay uniform.
  const auto issue = [&](int s) {
    if (s < stages) {
      bf16_t* stage_w = shared + (s % kStages) * L::kStage;
      bf16_t* stage_x = stage_w + 8 * L::kStride;
      const int64_t k0 = static_cast<int64_t>(s) * kBlockK;
      for (int c = lane; c < 8 * L::kChunks; c += 32) {
        const int row = c / L::kChunks, column = (c % L::kChunks) * 8;
        cp_async_16(stage_w + row * L::kStride + column, w_tile + row * K + k0 + column);
      }
      for (int c = lane; c < M * L::kChunks; c += 32) {
        const int row = c / L::kChunks, column = (c % L::kChunks) * 8;
        cp_async_16(stage_x + row * L::kStride + column, x + row * K + k0 + column);
      }
    }
    cp_async_commit();
  };

#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) issue(s);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int s = 0; s < stages; ++s) {
    cp_async_wait<kStages - 2>();  // stage s has landed
    __syncwarp();
    issue(s + kStages - 1);  // refills the slot stage s - 1 used
    const bf16_t* stage_w = shared + (s % kStages) * L::kStage;
    const bf16_t* stage_x = stage_w + 8 * L::kStride;
#pragma unroll
    for (int block = 0; block < kBlockK / 16; ++block) {
      const int column = block * 16 + 2 * t;
      // B (k16 x n8, "col"): b0 = W[n0 + g][k + 2t, +1], b1 = the same 8 columns on.
      uint32_t b[2], a[4];
      b[0] = *reinterpret_cast<const uint32_t*>(stage_w + g * L::kStride + column);
      b[1] = *reinterpret_cast<const uint32_t*>(stage_w + g * L::kStride + column + 8);
      // A (m16 x k16, "row"): a0/a2 = x row g, cols 2t (+8); a1/a3 = row g + 8 = 0.
      a[0] = g < M ? *reinterpret_cast<const uint32_t*>(stage_x + g * L::kStride + column) : 0u;
      a[2] = g < M ? *reinterpret_cast<const uint32_t*>(stage_x + g * L::kStride + column + 8) : 0u;
      a[1] = 0u;
      a[3] = 0u;
      mma_m16n8k16(acc, a, b);
    }
    __syncwarp();  // every lane is done with the slot before it is refilled
  }
  cp_async_wait<0>();
  // D (m16 x n8): acc0/1 = row g, cols n0 + 2t, +1 (rows g + 8 are padding).
  if (g < M)
    *reinterpret_cast<__nv_bfloat162*>(y + static_cast<int64_t>(g) * N + n0 + 2 * t) =
        __floats2bfloat162_rn(acc[0], acc[1]);
}

}  // namespace bf16_sequential_k

template <int kStages, int kBlockK>
struct Bf16SequentialKGemm {
  static constexpr std::size_t kSharedBytes =
      std::size_t{kStages} * bf16_sequential_k::Layout<kBlockK>::kStage * sizeof(bf16_t);

  /**
   * \param x   [M, K] contiguous BF16, 1 <= M <= 8
   * \param w   [N, K] contiguous BF16, N a multiple of 8
   * \param out [M, N] contiguous BF16
   * K must be a multiple of kBlockK, x and w 16-byte aligned.
   */
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w,
                  const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto N = SymbolicSize{"out_features"};
    auto K = SymbolicSize{"in_features"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({N, K}).with_dtype<bf16_t>().with_device(device).verify(w);
    TensorMatcher({M, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap();
    RuntimeCheck(m >= 1 && m <= 8, "BF16 sequential-K GEMM takes 1 to 8 rows, got ", m);
    RuntimeCheck(n % 8 == 0 && n / 8 <= INT32_MAX, "BF16 sequential-K GEMM needs N a multiple of 8, got ", n);
    RuntimeCheck(k % kBlockK == 0 && k / kBlockK <= INT32_MAX,
                 "BF16 sequential-K GEMM needs K a multiple of ", kBlockK, ", got ", k);
    RuntimeCheck(reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16 == 0 &&
                     reinterpret_cast<std::uintptr_t>(w.data_ptr()) % 16 == 0,
                 "BF16 sequential-K GEMM needs 16-byte aligned x and w");
    const auto kernel = bf16_sequential_k::bf16_sequential_k_gemm_kernel<kStages, kBlockK>;
    RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            static_cast<int>(kSharedBytes)));
    LaunchKernel(static_cast<uint32_t>(n / 8), 32, device.unwrap(), kSharedBytes)(
        kernel, static_cast<const bf16_t*>(x.data_ptr()), static_cast<const bf16_t*>(w.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()), static_cast<int>(m), static_cast<int>(n), k);
  }
};

}  // namespace sglang::qvac_grid
