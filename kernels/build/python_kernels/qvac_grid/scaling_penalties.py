# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: SGLang contributors
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
# qvac-grid kernel: the Triton kernel Inductor generates for the
# torch.compile'd apply_scaling_penalties (first-party copy of generated code):
#
#     @torch.compile(dynamic=True, backend=get_compiler_backend())
#     def apply_scaling_penalties(logits, scaling_penalties):
#         logits[:] = torch.where(
#             logits < 0, logits * scaling_penalties, logits / scaling_penalties)
#
# Triton lowers the fp32 division to div.full.f32, which ATen's division
# (div.rn.f32) does not reproduce, so the repetition penalty runs this kernel.
# The kernel exists only as Inductor output, so its body below is copied
# verbatim from that output (torch 2.14.1+cu130, Triton 3.8.0, dynamic shapes,
# fp32 logits and penalties) without the Inductor runtime decorator;
# tools/aot/regenerate_scaling_penalties_inductor.py reproduces that output.
# Inductor's autotuned launch configuration: XBLOCK 512, num_warps 8,
# num_stages 1 (the kernel is pointwise, so it does not change the results).

import triton
import triton.language as tl


@triton.jit
def triton_poi_fused_copy__div_lt_mul_where_0(in_ptr0, in_ptr1, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp3 = tl.load(in_ptr1 + (x0), xmask)
    tmp1 = tl.full([1], 0.0, tl.float32)
    tmp2 = tmp0 < tmp1
    tmp4 = tmp0 * tmp3
    tmp5 = (tmp0 / tmp3)
    tmp6 = tl.where(tmp2, tmp4, tmp5)
    tl.store(out_ptr1 + (x0), tmp6, xmask)
