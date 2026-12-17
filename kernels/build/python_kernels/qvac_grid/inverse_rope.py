# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
"""In-place RoPE (or its inverse) on the rotary tail of every head of one token per program."""
import triton
import triton.language as tl


@triton.jit
def _inverse_rope_tail(x, freqs, positions,
                       STRIDE_T: tl.constexpr, STRIDE_H: tl.constexpr,
                       HEADS: tl.constexpr, ROPE: tl.constexpr,
                       INVERSE: tl.constexpr):
    # x points at the first rotary feature of token 0, head 0; freqs is the
    # interleaved FP32 [max_pos, ROPE] (cos, sin) table of the fused_rope kernel.
    t = tl.program_id(0).to(tl.int64)
    pos = tl.load(positions + t).to(tl.int64)
    d = tl.arange(0, ROPE)
    h = tl.arange(0, HEADS)
    f = tl.load(freqs + pos * ROPE + d)
    f_re, f_im = tl.split(tl.reshape(f, (ROPE // 2, 2)))
    ptrs = x + t * STRIDE_T + h[:, None] * STRIDE_H + d[None, :]
    v = tl.load(ptrs).to(tl.float32)
    x_re, x_im = tl.split(tl.reshape(v, (HEADS, ROPE // 2, 2)))
    # (a + bi) * (c +- di), as fused_rope (<inverse>).
    if INVERSE:
        o_re = x_re * f_re[None, :] + x_im * f_im[None, :]
        o_im = x_im * f_re[None, :] - x_re * f_im[None, :]
    else:
        o_re = x_re * f_re[None, :] - x_im * f_im[None, :]
        o_im = x_im * f_re[None, :] + x_re * f_im[None, :]
    out = tl.reshape(tl.join(o_re, o_im), (HEADS, ROPE))
    tl.store(ptrs, out.to(tl.bfloat16))
