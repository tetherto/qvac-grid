# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: SGLang contributors
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
# qvac-grid kernel: the two Triton kernels Inductor generates for the
# torch.compile'd hyperconnection mix (first-party copy of generated code).
#
# Above 16 rows the gated residual mix runs torch.compile(_mix_compute):
#
#     w = F.silu(F.linear(x, w_down) / hc)          # mm + triton_poi_fused_div_silu_0
#     w = torch.sigmoid(F.linear(w, w_up))          # mm + ...
#     out = (w.unflatten(-1, (hc, hs)) * x.unflatten(-1, (hc, hs))).mean(-2)
#                                                   # ... triton_poi_fused_mean_mul_sigmoid_view_1
#
# The kernels exist only as Inductor output, so their bodies below are copied
# verbatim from that output (torch 2.14.1+cu130, Triton 3.8.0, dynamic row
# count, hc 4, hs 2560) without the Inductor runtime decorator;
# tools/aot/regenerate_hc_mix_inductor.py reproduces that output. Inductor's
# autotuned launch configurations: div_silu XBLOCK 128, num_warps 4;
# mean_mul_sigmoid XBLOCK 256, num_warps 4; num_stages 1 for both.

import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def triton_poi_fused_div_silu_0(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask).to(tl.float32)
    tmp1 = tl.full([1], 0.25, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp4 = -tmp3
    tmp5 = libdevice.exp(tmp4)
    tmp6 = tl.full([1], 1.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = (tmp3 / tmp7)
    tmp9 = tmp8.to(tl.float32)
    tl.store(in_out_ptr0 + (x0), tmp9, xmask)


@triton.jit
def triton_poi_fused_mean_mul_sigmoid_view_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 2560)
    x1 = xindex // 2560
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 10240*x1), xmask).to(tl.float32)
    tmp2 = tl.load(in_ptr1 + (x0 + 10240*x1), xmask).to(tl.float32)
    tmp5 = tl.load(in_ptr0 + (2560 + x0 + 10240*x1), xmask).to(tl.float32)
    tmp7 = tl.load(in_ptr1 + (2560 + x0 + 10240*x1), xmask).to(tl.float32)
    tmp11 = tl.load(in_ptr0 + (5120 + x0 + 10240*x1), xmask).to(tl.float32)
    tmp13 = tl.load(in_ptr1 + (5120 + x0 + 10240*x1), xmask).to(tl.float32)
    tmp17 = tl.load(in_ptr0 + (7680 + x0 + 10240*x1), xmask).to(tl.float32)
    tmp19 = tl.load(in_ptr1 + (7680 + x0 + 10240*x1), xmask).to(tl.float32)
    tmp1 = tl.sigmoid(tmp0)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp6 = tl.sigmoid(tmp5)
    tmp8 = tmp6 * tmp7
    tmp9 = tmp8.to(tl.float32)
    tmp10 = tmp4 + tmp9
    tmp12 = tl.sigmoid(tmp11)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp14.to(tl.float32)
    tmp16 = tmp10 + tmp15
    tmp18 = tl.sigmoid(tmp17)
    tmp20 = tmp18 * tmp19
    tmp21 = tmp20.to(tl.float32)
    tmp22 = tmp16 + tmp21
    tmp23 = tl.full([1], 4.0, tl.float32)
    tmp24 = (tmp22 / tmp23)
    tmp25 = tmp24.to(tl.float32)
    tl.store(out_ptr0 + (x2), tmp25, xmask)
