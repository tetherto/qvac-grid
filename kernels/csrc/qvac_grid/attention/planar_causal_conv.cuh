// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2024, Tri Dao (causal-conv1d, BSD-3-Clause)
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: the depthwise causal convolution (width 4) and SiLU in
// front of a linear-attention prefill, for a packed batch of sequences in a
// CUDA graph of fixed token count. A CUDA port of _causal_conv1d_fwd_kernel
// (kernels/ops/mamba/causal_conv1d_triton.py, adapted by SGLang from vLLM,
// which adapted it from causal-conv1d). It computes what that kernel does with
// OUTPUT_SPLIT_SIZE: equal channel groups (Q, K, V) leave as contiguous
// [tokens, plane] planes, and each sequence's carried window is replaced by
// its last three tokens.
//
// A thread walks the tokens of 8 neighbouring channels with the window in
// registers. The exponential and the reciprocal of the SiLU are the hardware
// approximations, so a BF16 result can differ from Triton's in its last bit.
#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include "attention/planar_causal_conv_kernel.cuh"

namespace sglang::qvac_grid {

struct PlanarCausalConv {
  /*!
   * \param x          bf16 [tokens, channels], rows any multiple of 8 apart
   * \param weight     float32 [channels, 4]
   * \param state      bf16 [slots, 3, channels], slots any stride apart: the carried windows
   * \param slots      int32 [seqs], negative for an unused row
   * \param has_state  bool [seqs]
   * \param offsets    int32 [seqs + 1]: the sequences' token offsets
   * \param out        bf16 [planes, tokens, channels / planes]
   */
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView weight, const tvm::ffi::TensorView state,
                  const tvm::ffi::TensorView slots, const tvm::ffi::TensorView has_state,
                  const tvm::ffi::TensorView offsets, const tvm::ffi::TensorView out) {
    using namespace host;
    constexpr int kTile = 128, kThreads = 128;
    auto T = SymbolicSize{"tokens"};
    auto C = SymbolicSize{"channels"};
    auto N = SymbolicSize{"seqs"};
    auto N1 = SymbolicSize{"offsets"};
    auto S = SymbolicSize{"slots"};
    auto G = SymbolicSize{"planes"};
    auto P = SymbolicSize{"plane"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({T, C}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(device).verify(x);
    TensorMatcher({C, 4}).with_dtype<float>().with_device(device).verify(weight);
    TensorMatcher({S, 3, C}).with_strides({-1, C, 1}).with_dtype<bf16_t>().with_device(device).verify(state);
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device).verify(slots);
    TensorMatcher({N1}).with_dtype<int32_t>().with_device(device).verify(offsets);
    TensorMatcher({G, T, P}).with_dtype<bf16_t>().with_device(device).verify(out);
    const auto tokens = T.unwrap(), channels = C.unwrap(), seqs = N.unwrap(), plane = P.unwrap();
    // kDLBool, which TensorMatcher has no C++ type for.
    CHECK_HOST(has_state.dtype().code == kDLBool && has_state.dtype().bits == 8 && has_state.dtype().lanes == 1 &&
               has_state.IsContiguous() && has_state.ndim() == 1 && has_state.size(0) == seqs &&
               has_state.device().device_type == kDLCUDA);
    CHECK_HOST(N1.unwrap() == seqs + 1 && G.unwrap() * plane == channels && plane % planar_conv::kLane == 0);
    CHECK_HOST(x.stride(0) % planar_conv::kLane == 0 && state.stride(0) % planar_conv::kLane == 0);
    for (const auto* t : {&x, &weight, &state, &out})
      CHECK_HOST(reinterpret_cast<intptr_t>(t->data_ptr()) % 16 == 0) << "16-byte vectors";
    const planar_conv::Params params{
        .x = static_cast<const __nv_bfloat16*>(x.data_ptr()),
        .weight = static_cast<const float*>(weight.data_ptr()),
        .state = static_cast<__nv_bfloat16*>(state.data_ptr()),
        .slots = static_cast<const int32_t*>(slots.data_ptr()),
        .has_state = static_cast<const bool*>(has_state.data_ptr()),
        .offsets = static_cast<const int32_t*>(offsets.data_ptr()),
        .out = static_cast<__nv_bfloat16*>(out.data_ptr()),
        .x_pitch = x.stride(0),
        .state_stride = state.stride(0),
        .tokens = static_cast<int32_t>(tokens),
        .seqs = static_cast<int32_t>(seqs),
        .channels = static_cast<int32_t>(channels),
        .plane = static_cast<int32_t>(plane),
    };
    const dim3 grid(static_cast<uint32_t>((channels + kThreads * planar_conv::kLane - 1) / (kThreads * planar_conv::kLane)),
                    static_cast<uint32_t>((tokens + kTile - 1) / kTile + seqs));
    LaunchKernel(grid, kThreads, device.unwrap())(planar_conv::planar_causal_conv_kernel<kTile>, params);
  }
};

}  // namespace sglang::qvac_grid
