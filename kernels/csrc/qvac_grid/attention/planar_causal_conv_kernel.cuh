// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2024, Tri Dao (causal-conv1d, BSD-3-Clause)
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// The kernel of planar_causal_conv.cuh, on plain pointers: a CUDA port of
// _causal_conv1d_fwd_kernel (see planar_causal_conv.cuh).
#pragma once
#include <cuda_bf16.h>

#include <cstdint>

namespace sglang::qvac_grid {
namespace planar_conv {
constexpr int kWidth = 4;
constexpr int kState = kWidth - 1;
constexpr int kLane = 8;  // channels per thread: one 16-byte vector

struct Params {
  const __nv_bfloat16* __restrict__ x;  // [tokens, x_pitch]
  const float* __restrict__ weight;     // [channels, 4]
  __nv_bfloat16* state;                 // [slots, 3, channels], oldest token first
  const int32_t* __restrict__ slots;    // [seqs], negative: no sequence
  const bool* __restrict__ has_state;   // [seqs]
  const int32_t* __restrict__ offsets;  // [seqs + 1]
  __nv_bfloat16* __restrict__ out;      // [planes, tokens, plane]
  int64_t x_pitch, state_stride;
  int32_t tokens, seqs, channels, plane;
};

struct alignas(16) Vec {
  uint32_t v[kLane / 2];
};

__device__ __forceinline__ void unpack(const Vec& in, float* out) {
#pragma unroll
  for (int i = 0; i < kLane / 2; ++i) {
    out[2 * i] = __uint_as_float(in.v[i] << 16);
    out[2 * i + 1] = __uint_as_float(in.v[i] & 0xffff0000u);
  }
}
__device__ __forceinline__ Vec load(const __nv_bfloat16* p) {
  return *reinterpret_cast<const Vec*>(p);
}
__device__ __forceinline__ float silu(float v) {
  float e, r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * -1.4426950408889634f));
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(1.0f + e));
  return v * r;
}

// One block owns up to kTile consecutive tokens of one sequence and
// blockDim.x * kLane channels of them. Blocks beyond the batch's last piece
// return, so one grid serves every split of a token bucket. A sequence's first
// block reads the carried window and then replaces it; no other block needs it.
template <int kTile>
__global__ void planar_causal_conv_kernel(const __grid_constant__ Params p) {
  static_assert(kTile >= kState && kTile % 4 == 0);
  const int c = (static_cast<int>(blockIdx.x * blockDim.x) + static_cast<int>(threadIdx.x)) * kLane;
  if (c >= p.channels) return;
  int seq = 0, piece = static_cast<int>(blockIdx.y), start = 0, end = p.offsets[0];
  for (; seq < p.seqs; ++seq) {
    start = end;
    end = p.offsets[seq + 1];
    const int pieces = (end - start + kTile - 1) / kTile;
    if (piece < pieces) break;
    piece -= pieces;
  }
  if (seq == p.seqs) return;
  const int slot = p.slots[seq];
  if (slot < 0) return;
  const int first = start + piece * kTile, last = min(first + kTile, end);

  float w[kWidth][kLane];
#pragma unroll
  for (int i = 0; i < kLane; ++i) {
    const auto row = reinterpret_cast<const float4*>(p.weight)[c + i];
    w[0][i] = row.x, w[1][i] = row.y, w[2][i] = row.z, w[3][i] = row.w;
  }
  const __nv_bfloat16* x = p.x + c;
  __nv_bfloat16* out = p.out + static_cast<int64_t>(c / p.plane) * p.tokens * p.plane + c % p.plane;

  float hist[kState + 4][kLane];  // the window, then the four tokens at hand
  if (piece > 0) {
#pragma unroll
    for (int s = 0; s < kState; ++s) unpack(load(x + (first - kState + s) * p.x_pitch), hist[s]);
  } else {
    __nv_bfloat16* state = p.state + slot * p.state_stride + c;
    Vec old[kState] = {};
    if (p.has_state[seq]) {
#pragma unroll
      for (int s = 0; s < kState; ++s) old[s] = load(state + static_cast<int64_t>(s) * p.channels);
    }
    const int len = end - start;
#pragma unroll
    for (int s = 0; s < kState; ++s) {
      unpack(old[s], hist[s]);
      const int t = len - kState + s;  // negative: the token is still one of the old window's
      const Vec next = t >= 0 ? load(x + (start + t) * p.x_pitch) : old[kState + t];
      *reinterpret_cast<Vec*>(state + static_cast<int64_t>(s) * p.channels) = next;
    }
  }
  for (int t = first; t < last; t += 4) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (t + j < last) unpack(load(x + (t + j) * p.x_pitch), hist[kState + j]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (t + j >= last) break;
      Vec y;
#pragma unroll
      for (int i = 0; i < kLane / 2; ++i) {
        float v[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int l = 2 * i + k;
          v[k] = silu(hist[j][l] * w[0][l] + hist[j + 1][l] * w[1][l] + hist[j + 2][l] * w[2][l] + hist[j + 3][l] * w[3][l]);
        }
        const auto packed = __floats2bfloat162_rn(v[0], v[1]);
        y.v[i] = *reinterpret_cast<const uint32_t*>(&packed);
      }
      *reinterpret_cast<Vec*>(out + static_cast<int64_t>(t + j) * p.plane) = y;
    }
#pragma unroll
    for (int s = 0; s < kState; ++s) {
#pragma unroll
      for (int i = 0; i < kLane; ++i) hist[s][i] = hist[s + 4][i];
    }
  }
}
}  // namespace planar_conv
}  // namespace sglang::qvac_grid
