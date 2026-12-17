// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: hyperconnection combine of one sublayer fused with the
// grouped Gemma RMSNorm that opens the next sublayer's mix (one launch).
//
// It replaces three launches of the stock JIT kernels,
//
//   hc_combine_gate_kernel  -> hc_combine_apply_kernel   (elementwise/hc_combine.cuh,
//                                                          HcCombineSplitKernel)
//   -> grouped_gemma_rmsnorm_kernel                       (elementwise/grouped_gemma_rmsnorm.cuh)
//
// and keeps every element's arithmetic and every reduction order of that
// chain, so `combined` and `normalized` are bit-identical to it:
//
// - gate: thread t of this CTA is thread t of the 256-thread reference the
//   split gate replays (ref_tid = split * 32 + lane), with the same per-thread
//   vector order, the same warp reduction and the same in-order sum of the
//   kSplit warp partials;
// - apply: r + a * y per element, stored as the 2-byte dtype before the norm
//   reads it back, as the stock chain does through memory;
// - norm: thread t owns vectors t and t + kNormThreads of its group, the
//   pre-Blackwell (16-byte vector, two loads) layout of the stock kernel, with
//   the same warp and cross-warp reductions.
//
// The stock kernels have the same fusion for Blackwell only
// (hc_combine_norm_decode_kernel): it uses 32-byte vectors, which pre-Blackwell
// targets do not have, and matches the Blackwell norm layout.
// This file is the pre-Blackwell counterpart; it must be re-derived when either
// stock kernel changes.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang::qvac_grid {

struct HcCombineNormParams {
  const void* block_output;     // [M, H]
  const void* residual;         // [M, HC * H]
  const void* normed_residual;  // [M, HC * H]
  const void* inject_weight;    // [HC, HC * H]
  const void* norm_weight;      // [HC * H], the next mix's hc_norm weight
  void* combined;               // [M, HC * H]
  void* normalized;             // [M, HC * H]
  float eps;
};

// One CTA per (row, branch). All kGateThreads threads reduce the branch's
// gate; the first kHiddenSize / 16 of them then combine and normalize the
// branch's kHiddenSize elements, two 16-byte vectors each.
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(256) void hc_combine_norm_kernel(const HcCombineNormParams __grid_constant__ params) {
  using namespace device;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kGateThreads = 256;
  constexpr uint32_t kGateWarps = kGateThreads / kWarpThreads;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kGateVecsPerThread = kVecsPerRow / kGateThreads;
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;
  constexpr uint32_t kNormThreads = kHiddenSize / 16;
  constexpr uint32_t kNormWarps = kNormThreads / kWarpThreads;
  constexpr uint32_t kNormLoads = 2;

  const uint32_t m = blockIdx.x / kHcCount;
  const uint32_t c = blockIdx.x % kHcCount;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp_id = tid / kWarpThreads;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
  const auto wc_ptr = static_cast<const Float*>(params.inject_weight) + static_cast<int64_t>(c) * kRowSize;
  const auto norm_weight_ptr = pointer::offset<Float>(params.norm_weight, static_cast<int64_t>(c) * kHiddenSize);
  const auto combined_ptr = pointer::offset<Float>(params.combined, static_cast<int64_t>(m) * kRowSize);
  const auto normalized_ptr = pointer::offset<Float>(params.normalized, static_cast<int64_t>(m) * kRowSize);

  __shared__ float gate_partials[kGateWarps];
  __shared__ float norm_smem[kWarpThreads];

  PDLWaitPrimary<kUsePDL>();

  // Gate: hc_combine_gate_kernel for every split of this (row, branch).
  {
    Storage n_vec[kGateVecsPerThread];
#pragma unroll
    for (uint32_t j = 0; j < kGateVecsPerThread; ++j) {
      n_vec[j].load(n_ptr, tid + j * kGateThreads);
    }
    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kGateVecsPerThread; ++j) {
      Storage w_vec;
      w_vec.load(wc_ptr, tid + j * kGateThreads);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [nx, ny] = cast<fp32x2_t>(n_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
        sum += nx * wx + ny * wy;
      }
    }
    sum = warp::reduce_sum(sum);
    if (tid % kWarpThreads == 0) {
      gate_partials[warp_id] = sum;
    }
  }
  __syncthreads();

  // Warps past the norm threads only take part in the gate reduction. The
  // apply and norm loads stay after it: issuing them first measured slower
  // (4.2 us against 3.3 us per launch on H100).
  const bool norm_thread = tid < kNormThreads;
  Storage combined_vec[kNormLoads];
  Storage weight_vec[kNormLoads];
  if (norm_thread) {
    // hc_combine_apply_kernel: in-order sum of the partials, gate, r + a * y.
    float total = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < kGateWarps; ++s) {
      total += gate_partials[s];
    }
    const float a = 2.0f / (1.0f + math::exp(-total / kHcCount));

#pragma unroll
    for (uint32_t j = 0; j < kNormLoads; ++j) {
      const uint32_t vec_in_branch = tid + j * kNormThreads;
      Storage r_vec;
      r_vec.load(r_ptr, c * kVecsPerBranch + vec_in_branch);
      Storage y_vec;
      y_vec.load(y_ptr, vec_in_branch);
      weight_vec[j].load(norm_weight_ptr, vec_in_branch);
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
        const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
        // The 2-byte store rounds before the norm, as the stock chain's
        // memory round trip does.
        combined_vec[j][i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
      }
      combined_vec[j].store(combined_ptr, c * kVecsPerBranch + vec_in_branch);
    }

    // grouped_gemma_rmsnorm_kernel, pre-Blackwell layout: two vectors per
    // thread, summed in load order.
    float sum_of_squares = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kNormLoads; ++j) {
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [x, y] = cast<fp32x2_t>(combined_vec[j][i]);
        sum_of_squares += x * x + y * y;
      }
    }
    norm_smem[warp_id] = warp::reduce_sum(sum_of_squares);
  }
  __syncthreads();
  if (warp_id == 0) {
    const auto local_sum = tid < kNormWarps ? norm_smem[tid] : 0.0f;
    const float sum_of_squares = warp::reduce_sum(local_sum);
    norm_smem[tid] = math::rsqrt(sum_of_squares / kHiddenSize + params.eps);
  }
  __syncthreads();
  if (norm_thread) {
    const float norm_factor = norm_smem[warp_id];
#pragma unroll
    for (uint32_t j = 0; j < kNormLoads; ++j) {
      Storage output_vec;
#pragma unroll
      for (uint32_t i = 0; i < kVecLen / 2; ++i) {
        const auto [ix, iy] = cast<fp32x2_t>(combined_vec[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(weight_vec[j][i]);
        output_vec[i] = cast<Float2>(fp32x2_t{ix * norm_factor * (1.0f + wx), iy * norm_factor * (1.0f + wy)});
      }
      output_vec.store(normalized_ptr, c * kVecsPerBranch + tid + j * kNormThreads);
    }
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineNormKernel {
  static_assert(sizeof(DType) == 2, "HcCombineNorm only supports 2-byte dtypes");
  static_assert(kHcCount > 0, "kHcCount must be positive");
  // The stock kernels' own shape limits: the gate and the norm.
  static_assert((kHcCount * kHiddenSize) % (256 * 8) == 0, "kHcCount * kHiddenSize must be a multiple of 2048");
  static_assert(kHiddenSize % 512 == 0, "kHiddenSize must be a multiple of 512");
  static_assert(kHiddenSize / 16 > 32 && kHiddenSize / 16 <= 256, "the norm needs 2 to 8 warps of the gate CTA");
  static constexpr auto kernel = hc_combine_norm_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;

  /**
   * \param block_output    [M, H] contiguous
   * \param residual        [M, HC * H] contiguous
   * \param normed_residual [M, HC * H] contiguous
   * \param inject_weight   [HC, HC * H] contiguous
   * \param norm_weight     [HC * H], the weight of the norm applied to `combined`
   * \param combined        [M, HC * H] contiguous, residual + gate * block_output
   * \param normalized      [M, HC * H] contiguous, grouped Gemma RMSNorm of `combined`
   * \param eps             RMSNorm epsilon of that norm
   */
  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::TensorView combined,
      const tvm::ffi::TensorView normalized,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(device).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(device)
        .verify(residual)
        .verify(normed_residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(inject_weight);
    TensorMatcher({kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(norm_weight);

    const auto params = HcCombineNormParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .inject_weight = inject_weight.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .combined = combined.data_ptr(),
        .normalized = normalized.data_ptr(),
        .eps = eps,
    };
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    LaunchKernel(num_tokens * static_cast<uint32_t>(kHcCount), 256, device.unwrap())
        .enable_pdl(kUsePDL)(kernel, params);
  }
};

struct HcCombineNormGateParams {
  const void* block_output;        // [M, H]
  const void* residual;            // [M, HC * H]
  const void* normed_residual;     // [M, HC * H], read only without gate_in
  const float* gate_in;            // [M, HC] gate sums of this combine, or nullptr
  const void* inject_weight;       // [HC, HC * H], read only without gate_in
  const void* norm_weight;         // [HC * H], the next mix's hc_norm weight
  const void* next_inject_weight;  // [HC, HC * H] of the next combine, or nullptr
  void* combined;                  // [M, HC * H]
  void* normalized;                // [M, HC * H]
  float* gate_out;                 // [M, HC], written when next_inject_weight is set
  float eps;
};

namespace hc_combine_norm_gate_detail {

constexpr uint32_t kGateThreads = 256;

// Thread tid's warp-reduced partial dot of a row with inject row g, in the
// stock gate's order: thread tid of the 256-thread reference sums its vectors
// tid + j * 256 in order, two products per pair. The row is read from shared
// memory, one vector at a time.
template <uint32_t kVecsPerThread, typename Float, typename Storage>
SGL_DEVICE float gate_warp_sum(const Storage* row, const Float* wg_ptr, uint32_t tid) {
  using namespace device;
  constexpr uint32_t kVecLen = 8;
  float sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    const Storage n_vec = row[tid + j * kGateThreads];
    Storage w_vec;
    w_vec.load(wg_ptr, tid + j * kGateThreads);
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [nx, ny] = cast<fp32x2_t>(n_vec[i]);
      const auto [wx, wy] = cast<fp32x2_t>(w_vec[i]);
      sum += nx * wx + ny * wy;
    }
  }
  return warp::reduce_sum(sum);
}

// The kHcCount gate sums of the row staged in shared memory against `inject`
// ([kHcCount, kRowSize]): hc_combine_kernel's per-thread dots and warp
// reductions, then the in-order sum of its eight warp partials. Every thread
// of the CTA calls it; the sums are valid in `sums` on return.
template <int64_t kHcCount, int64_t kRowSize, typename Float, typename Storage>
SGL_DEVICE void gate_sums(const Storage* row, const Float* inject, float (&partials)[kHcCount][kGateThreads / 32],
                          float (&sums)[kHcCount], uint32_t tid) {
  constexpr uint32_t kVecsPerThread = kRowSize / 8 / kGateThreads;
  constexpr uint32_t kGateWarps = kGateThreads / 32;
  if (tid < kGateThreads) {
#pragma unroll
    for (int64_t g = 0; g < kHcCount; ++g) {
      const float sum = gate_warp_sum<kVecsPerThread, Float>(row, inject + g * kRowSize, tid);
      if (tid % 32 == 0) partials[g][tid / 32] = sum;
    }
  }
  __syncthreads();
  if (tid < kHcCount) {
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < kGateWarps; ++w) {
      total += partials[tid][w];
    }
    sums[tid] = total;
  }
  __syncthreads();
}

}  // namespace hc_combine_norm_gate_detail

// One CTA per row, kHcCount * kHiddenSize / 16 threads: the row-wide variant
// of hc_combine_norm_kernel for batches past its row limit, which also
// carries the gate to the next combine. The row lives in shared memory
// between the stages.
//
// - gate: from gate_in when given (the sums a previous launch reduced for
//   this combine), else from the normalized row as hc_combine_kernel reduces
//   it;
// - apply and norm: branch c is owned by threads [c * kNormThreads,
//   (c + 1) * kNormThreads), which do exactly what thread (tid - c *
//   kNormThreads) of hc_combine_norm_kernel's CTA for (row, c) does;
// - next gate: threads 0..255 reduce the next combine's kHcCount gate sums
//   from the row just normalized, so that combine reads 16 bytes per row
//   instead of the normalized row and its inject weight.
//
// Every value is bit-identical to hc_combine (or hc_combine_split) followed
// by grouped_gemma_rmsnorm, and the stored sums to the gate sums the next
// combine would reduce itself (tests/kernels/hc_combine_norm_bitwise.cpp).
template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename Float>
__global__ __launch_bounds__(kHcCount * kHiddenSize / 16, 2) void hc_combine_norm_gate_kernel(
    const HcCombineNormGateParams __grid_constant__ params) {
  using namespace device;
  using namespace hc_combine_norm_gate_detail;
  using Float2 = packed_t<Float>;
  using Storage = AlignedVector<Float2, 4>;  // 8 elements, 16 bytes
  constexpr uint32_t kVecLen = 8;
  constexpr uint32_t kGateWarps = kGateThreads / kWarpThreads;
  constexpr int64_t kRowSize = kHcCount * kHiddenSize;
  constexpr uint32_t kVecsPerRow = kRowSize / kVecLen;
  constexpr uint32_t kVecsPerBranch = kHiddenSize / kVecLen;
  constexpr uint32_t kNormThreads = kHiddenSize / 16;
  constexpr uint32_t kThreads = kHcCount * kNormThreads;
  constexpr uint32_t kNormWarps = kNormThreads / kWarpThreads;
  constexpr uint32_t kNormLoads = 2;
  static_assert(kNormThreads % kWarpThreads == 0, "a branch must own whole warps");
  static_assert(kVecsPerRow % kThreads == 0, "the row must split evenly over the CTA");

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid % kWarpThreads;
  const uint32_t c = tid / kNormThreads;
  const uint32_t norm_tid = tid % kNormThreads;
  const uint32_t norm_warp = norm_tid / kWarpThreads;

  const auto y_ptr = pointer::offset<Float>(params.block_output, static_cast<int64_t>(m) * kHiddenSize);
  const auto r_ptr = pointer::offset<Float>(params.residual, static_cast<int64_t>(m) * kRowSize);
  const auto norm_weight_ptr = pointer::offset<Float>(params.norm_weight, static_cast<int64_t>(c) * kHiddenSize);
  const auto combined_ptr = pointer::offset<Float>(params.combined, static_cast<int64_t>(m) * kRowSize);
  const auto normalized_ptr = pointer::offset<Float>(params.normalized, static_cast<int64_t>(m) * kRowSize);

  __shared__ float gate_partials[kHcCount][kGateWarps];
  __shared__ float sums[kHcCount];
  __shared__ float norm_partials[kHcCount][kNormWarps];
  __shared__ float norm_factor[kHcCount];
  __shared__ Storage row[kVecsPerRow];

  PDLWaitPrimary<kUsePDL>();

  // Gate sums of this combine: carried, or reduced from the normalized row.
  if (params.gate_in != nullptr) {
    if (tid < kHcCount) sums[tid] = params.gate_in[static_cast<int64_t>(m) * kHcCount + tid];
    __syncthreads();
  } else {
    const auto n_ptr = pointer::offset<Float>(params.normed_residual, static_cast<int64_t>(m) * kRowSize);
#pragma unroll
    for (uint32_t v = tid; v < kVecsPerRow; v += kThreads) {
      row[v].load(n_ptr, v);
    }
    __syncthreads();
    gate_sums<kHcCount, kRowSize>(row, static_cast<const Float*>(params.inject_weight), gate_partials, sums, tid);
  }
  const float a = 2.0f / (1.0f + math::exp(-sums[c] / kHcCount));

  // Apply and norm of branch c: hc_combine_norm_kernel's thread norm_tid,
  // with the combined vectors held in shared memory instead of registers.
  float sum_of_squares = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kNormLoads; ++j) {
    const uint32_t vec_in_branch = norm_tid + j * kNormThreads;
    const uint32_t vec_in_row = c * kVecsPerBranch + vec_in_branch;
    Storage r_vec;
    r_vec.load(r_ptr, vec_in_row);
    Storage y_vec;
    y_vec.load(y_ptr, vec_in_branch);
    Storage combined_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [rx, ry] = cast<fp32x2_t>(r_vec[i]);
      const auto [yx, yy] = cast<fp32x2_t>(y_vec[i]);
      combined_vec[i] = cast<Float2>(fp32x2_t{rx + a * yx, ry + a * yy});
    }
    combined_vec.store(combined_ptr, vec_in_row);
    row[vec_in_row] = combined_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [x, y] = cast<fp32x2_t>(combined_vec[i]);
      sum_of_squares += x * x + y * y;
    }
  }
  sum_of_squares = warp::reduce_sum(sum_of_squares);
  if (lane == 0) norm_partials[c][norm_warp] = sum_of_squares;
  __syncthreads();
  if (norm_warp == 0) {
    const auto local_sum = lane < kNormWarps ? norm_partials[c][lane] : 0.0f;
    const float total = warp::reduce_sum(local_sum);
    if (lane == 0) norm_factor[c] = math::rsqrt(total / kHiddenSize + params.eps);
  }
  __syncthreads();
  const float factor = norm_factor[c];
#pragma unroll
  for (uint32_t j = 0; j < kNormLoads; ++j) {
    const uint32_t vec_in_branch = norm_tid + j * kNormThreads;
    const uint32_t vec_in_row = c * kVecsPerBranch + vec_in_branch;
    const Storage combined_vec = row[vec_in_row];
    Storage weight_vec;
    weight_vec.load(norm_weight_ptr, vec_in_branch);
    Storage output_vec;
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [ix, iy] = cast<fp32x2_t>(combined_vec[i]);
      const auto [wx, wy] = cast<fp32x2_t>(weight_vec[i]);
      output_vec[i] = cast<Float2>(fp32x2_t{ix * factor * (1.0f + wx), iy * factor * (1.0f + wy)});
    }
    output_vec.store(normalized_ptr, vec_in_row);
    row[vec_in_row] = output_vec;
  }

  // Gate sums of the next combine, from the row just normalized.
  if (params.next_inject_weight != nullptr) {
    __syncthreads();
    gate_sums<kHcCount, kRowSize>(row, static_cast<const Float*>(params.next_inject_weight), gate_partials, sums,
                                  tid);
    if (tid < kHcCount) params.gate_out[static_cast<int64_t>(m) * kHcCount + tid] = sums[tid];
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kHcCount, int64_t kHiddenSize, bool kUsePDL, typename DType>
struct HcCombineNormGateKernel {
  static_assert(sizeof(DType) == 2, "HcCombineNormGate only supports 2-byte dtypes");
  static_assert(kHcCount > 0, "kHcCount must be positive");
  static_assert((kHcCount * kHiddenSize) % (256 * 8) == 0, "kHcCount * kHiddenSize must be a multiple of 2048");
  static_assert(kHiddenSize % 512 == 0, "kHiddenSize must be a multiple of 512");
  static constexpr uint32_t kThreads = static_cast<uint32_t>(kHcCount * kHiddenSize / 16);
  static_assert(kThreads >= 256 && kThreads <= 1024, "the row CTA needs 256 to 1,024 threads");
  static constexpr auto kernel = hc_combine_norm_gate_kernel<kHcCount, kHiddenSize, kUsePDL, DType>;

  /**
   * \param block_output       [M, H] contiguous
   * \param residual           [M, HC * H] contiguous
   * \param normed_residual    [M, HC * H] contiguous; its gate is reduced when gate_in is absent
   * \param gate_in            [M, HC] fp32 gate sums of this combine, or None
   * \param inject_weight      [HC, HC * H] contiguous
   * \param norm_weight        [HC * H], the weight of the norm applied to `combined`
   * \param next_inject_weight [HC, HC * H] of the combine that follows the next mix, or None
   * \param combined           [M, HC * H] contiguous, residual + gate * block_output
   * \param normalized         [M, HC * H] contiguous, grouped Gemma RMSNorm of `combined`
   * \param gate_out           [M, HC] fp32, the next combine's gate sums (with next_inject_weight)
   * \param eps                RMSNorm epsilon of that norm
   */
  static void
  run(const tvm::ffi::TensorView block_output,
      const tvm::ffi::TensorView residual,
      const tvm::ffi::TensorView normed_residual,
      const tvm::ffi::Optional<tvm::ffi::TensorView> gate_in,
      const tvm::ffi::TensorView inject_weight,
      const tvm::ffi::TensorView norm_weight,
      const tvm::ffi::Optional<tvm::ffi::TensorView> next_inject_weight,
      const tvm::ffi::TensorView combined,
      const tvm::ffi::TensorView normalized,
      const tvm::ffi::Optional<tvm::ffi::TensorView> gate_out,
      float eps) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();

    TensorMatcher({M, kHiddenSize}).with_dtype<DType>().with_device(device).verify(block_output);
    TensorMatcher({M, kHcCount * kHiddenSize})
        .with_dtype<DType>()
        .with_device(device)
        .verify(residual)
        .verify(normed_residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({kHcCount, kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(inject_weight);
    TensorMatcher({kHcCount * kHiddenSize}).with_dtype<DType>().with_device(device).verify(norm_weight);
    const float* gate_in_ptr = nullptr;
    if (gate_in.has_value()) {
      TensorMatcher({M, kHcCount}).with_dtype<fp32_t>().with_device(device).verify(gate_in.value());
      gate_in_ptr = static_cast<const float*>(gate_in.value().data_ptr());
    }
    RuntimeCheck(next_inject_weight.has_value() == gate_out.has_value(),
                 "hc_combine_norm_gate: next_inject_weight and gate_out must both be given or both omitted");
    const void* next_inject_ptr = nullptr;
    float* gate_out_ptr = nullptr;
    if (next_inject_weight.has_value()) {
      TensorMatcher({kHcCount, kHcCount * kHiddenSize})
          .with_dtype<DType>()
          .with_device(device)
          .verify(next_inject_weight.value());
      TensorMatcher({M, kHcCount}).with_dtype<fp32_t>().with_device(device).verify(gate_out.value());
      next_inject_ptr = next_inject_weight.value().data_ptr();
      gate_out_ptr = static_cast<float*>(gate_out.value().data_ptr());
    }

    const auto params = HcCombineNormGateParams{
        .block_output = block_output.data_ptr(),
        .residual = residual.data_ptr(),
        .normed_residual = normed_residual.data_ptr(),
        .gate_in = gate_in_ptr,
        .inject_weight = inject_weight.data_ptr(),
        .norm_weight = norm_weight.data_ptr(),
        .next_inject_weight = next_inject_ptr,
        .combined = combined.data_ptr(),
        .normalized = normalized.data_ptr(),
        .gate_out = gate_out_ptr,
        .eps = eps,
    };
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    LaunchKernel(num_tokens, kThreads, device.unwrap()).enable_pdl(kUsePDL)(kernel, params);
  }
};

}  // namespace sglang::qvac_grid
