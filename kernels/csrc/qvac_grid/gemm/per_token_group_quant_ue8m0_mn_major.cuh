// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: SGLang contributors
// SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
// qvac-grid kernel: UE8M0 FP8 group quantization that writes its fp32 scales
// MN-major and TMA-aligned, the layout DeepGEMM's SM90 FP8 GEMM reads
// (one launch).
//
// It replaces two launches before every block-FP8 linear whose activation
// scales are UE8M0 (deepgemm_w8a8_block_fp8_linear_with_fallback with
// act_scale_ue8m0 on SM90):
//
//   per_token_group_quant_8bit_v2_kernel<NaiveScheduler, G, G / 16, T, fp8_e4m3_t,
//       IS_COLUMN_MAJOR false, SCALE_UE8M0 true, FUSE_SILU_AND_MUL false>
//                                 (gemm/per_token_group_quant_8bit_v2.cuh; row-major scales)
//   -> deep_gemm::transpose_fp32  (fp8_gemm_nt's get_mn_major_tma_aligned_tensor)
//
// That quantizer has no instantiation with power-of-two fp32 scales in that
// layout: its column-major UE8M0 scales are the packed bytes SM100 reads. This
// kernel is that instantiation's body, through the scheduler and helpers of the
// header it includes, with one difference: the scale of (token, group) is
// stored at group * stride + token instead of token * groups + group. FP8 codes
// and scale values therefore have the same bits; the scale buffer equals
// transpose_fp32's output at every element the GEMM reads (the alignment
// padding is unwritten on both paths).
//
// Re-derive it when that instantiation of per_token_group_quant_8bit_v2_kernel
// changes.
#pragma once
#include <gemm/per_token_group_quant_8bit_v2.cuh>

namespace sglang::qvac_grid {

template <int GROUP_SIZE, int THREADS_PER_SUBWARP, typename T, bool kUsePDL>
__global__ void per_token_group_quant_ue8m0_mn_major_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    const int subwarps_per_block,
    const int hidden_dim_num_groups,
    const int scale_hidden_stride) {
  using dst_dtype_info = DtypeInfo<fp8_e4m3_t>;

  device::PDLWaitPrimary<kUsePDL>();

  NaiveScheduler::template execute<false, GROUP_SIZE, THREADS_PER_SUBWARP>(
      subwarps_per_block,
      hidden_dim_num_groups,
      nullptr,
      0,
      [&](const int expert_idx,
          const int token_idx,
          const int hidden_dim_group_idx,
          const int lane_id,
          const int input_group_start_offset) {
        constexpr uint32_t INPUT_PRIMARY_VEC_SIZE = INPUT_PRIMARY_VEC_NUM_BYTES / sizeof(T);
        constexpr uint32_t INPUT_PRIMARY_INT4_SIZE = INPUT_PRIMARY_VEC_NUM_BYTES / sizeof(int4);

        const int offset_num_groups = token_idx * hidden_dim_num_groups + hidden_dim_group_idx;

        int4 input_primary_int4[INPUT_PRIMARY_INT4_SIZE];
        T* input_primary_vec = reinterpret_cast<T*>(input_primary_int4);
#pragma unroll
        for (uint32_t j = 0; j < INPUT_PRIMARY_INT4_SIZE; ++j) {
          input_primary_int4[j] =
              reinterpret_cast<const int4*>(input + input_group_start_offset + lane_id * INPUT_PRIMARY_VEC_SIZE)[j];
        }

        // The only difference from the pinned row-major instantiation.
        float* scale_output = output_s + hidden_dim_group_idx * scale_hidden_stride + token_idx;

        float local_absmax = LOCAL_ABSMAX_ABS;
#pragma unroll
        for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; ++j) {
          const float val = static_cast<float>(input_primary_vec[j]);
          local_absmax = fmaxf(local_absmax, fabsf(val));
        }

        local_absmax = GroupReduceMax<THREADS_PER_SUBWARP>(local_absmax);

        float y_scale, y_scale_inv;
        calculate_fp8_scales<true, dst_dtype_info>(local_absmax, y_scale, y_scale_inv);
        if (lane_id == 0) {
          *scale_output = y_scale_inv;
        }
        float2 y_scale_repeated = {y_scale, y_scale};

        int4 output_buf;
        const auto output_buf_ptr = reinterpret_cast<__nv_fp8x2_storage_t*>(&output_buf);
#pragma unroll
        for (uint32_t j = 0; j < INPUT_PRIMARY_VEC_SIZE; j += 2) {
          float2 inputx2 = {static_cast<float>(input_primary_vec[j]), static_cast<float>(input_primary_vec[j + 1])};
          float2 outputx2 = fmul2_rn(inputx2, y_scale_repeated);
          outputx2.x = fminf(fmaxf(outputx2.x, dst_dtype_info::MIN), dst_dtype_info::MAX);
          outputx2.y = fminf(fmaxf(outputx2.y, dst_dtype_info::MIN), dst_dtype_info::MAX);
          output_buf_ptr[j / 2] = __nv_cvt_float2_to_fp8x2(outputx2, __NV_SATFINITE, __NV_E4M3);
        }

        *reinterpret_cast<int4*>(output_q + offset_num_groups * GROUP_SIZE + lane_id * INPUT_PRIMARY_VEC_SIZE) =
            output_buf;
        (void)expert_idx;
      });

  device::PDLTriggerSecondary<kUsePDL>();
}

template <typename T, bool kUsePDL>
struct PerTokenGroupQuantUe8m0MnMajor {
  template <int GROUP_SIZE>
  static void launch(
      const DLDevice& device,
      int hidden_dim_num_groups,
      int num_groups,
      int scale_hidden_stride,
      const void* input,
      void* output_q,
      void* output_s) {
    constexpr int THREADS_PER_SUBWARP = GROUP_SIZE / 16;
    static_assert(THREADS_PER_SUBWARP * INPUT_PRIMARY_VEC_NUM_BYTES == GROUP_SIZE * static_cast<int>(sizeof(T)));
    int subwarps_per_block;
    dim3 grid, block;
    // NaiveScheduler's configuration for a plain (one expert) call.
    NaiveScheduler::compute_exec_config(
        THREADS_PER_SUBWARP, 1, hidden_dim_num_groups, num_groups, subwarps_per_block, grid, block);
    // Prefill-sized inputs: 256-thread blocks instead of the scheduler's 32 (at
    // most 16 subwarps), so an SM holds a full thread complement rather than
    // its 32-block limit; each group's work is unchanged (the scheduler indexes
    // groups by block and subwarp). Smaller inputs keep that configuration.
    constexpr int kWideSubwarps = 256 / THREADS_PER_SUBWARP;
    constexpr int kWideMinGroups = 65536;
    if (num_groups >= kWideMinGroups && num_groups % kWideSubwarps == 0) {
      subwarps_per_block = kWideSubwarps;
      grid = dim3(num_groups / kWideSubwarps);
      block = dim3(kWideSubwarps * THREADS_PER_SUBWARP);
    }
    host::LaunchKernel(grid, block, device)
        .enable_pdl(kUsePDL)(
            per_token_group_quant_ue8m0_mn_major_kernel<GROUP_SIZE, THREADS_PER_SUBWARP, T, kUsePDL>,
            static_cast<const T*>(input),
            static_cast<fp8_e4m3_t*>(output_q),
            static_cast<float*>(output_s),
            subwarps_per_block,
            hidden_dim_num_groups,
            scale_hidden_stride);
  }

  /**
   * \param input      [M, K] contiguous
   * \param output_q   [M, K] contiguous FP8 E4M3 codes
   * \param output_s   [K / group_size, align(M, 4)] contiguous fp32: the
   *                   power-of-two scale of (token, group) at [group, token]
   * \param group_size 16, 32, 64 or 128
   */
  static void
  run(const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView output_q,
      const tvm::ffi::TensorView output_s,
      int64_t group_size) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto K = SymbolicSize{"hidden_size"};
    auto G = SymbolicSize{"num_groups"};
    auto A = SymbolicSize{"aligned_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({M, K}).with_dtype<T>().with_device(device).verify(input);
    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(output_q);
    TensorMatcher({G, A}).with_dtype<fp32_t>().with_device(device).verify(output_s);
    const int64_t tokens = M.unwrap();
    const int64_t groups = G.unwrap();
    RuntimeCheck(tokens > 0 && K.unwrap() == groups * group_size, "hidden size must be groups * group_size");
    RuntimeCheck(A.unwrap() == (tokens + 3) / 4 * 4, "scale storage must hold align(tokens, 4) columns");
    // The kernel indexes elements with int.
    RuntimeCheck(tokens * K.unwrap() <= INT32_MAX, "input has more than INT32_MAX elements");

    const DLDevice dev = input.device();
    const auto hidden_dim_num_groups = static_cast<int>(groups);
    const auto num_groups = static_cast<int>(tokens * groups);
    const auto stride = static_cast<int>(A.unwrap());
    switch (group_size) {
      case 16:
        launch<16>(dev, hidden_dim_num_groups, num_groups, stride, input.data_ptr(), output_q.data_ptr(),
                   output_s.data_ptr());
        break;
      case 32:
        launch<32>(dev, hidden_dim_num_groups, num_groups, stride, input.data_ptr(), output_q.data_ptr(),
                   output_s.data_ptr());
        break;
      case 64:
        launch<64>(dev, hidden_dim_num_groups, num_groups, stride, input.data_ptr(), output_q.data_ptr(),
                   output_s.data_ptr());
        break;
      case 128:
        launch<128>(dev, hidden_dim_num_groups, num_groups, stride, input.data_ptr(), output_q.data_ptr(),
                    output_s.data_ptr());
        break;
      default:
        Panic("Unsupported group_size ", group_size);
    }
  }
};

}  // namespace sglang::qvac_grid
