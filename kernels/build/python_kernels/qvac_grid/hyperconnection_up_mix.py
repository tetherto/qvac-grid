# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
# qvac-grid kernel: the hyperconnection mix's up projection, sigmoid gate and
# stream mean in one pass, for the row counts that take the compiled mix.
#
# The compiled mix (qvac_grid.hyperconnection_mix) computes, for row m and
# feature h of one stream (width HS, four streams),
#
#     up[m, c * HS + h] = BF16(sum_k lowrank[m, k] * w_up[c * HS + h, k])  (GEMM)
#     out[m, h] = (((s0 * x0 + s1 * x1) + s2 * x2) + s3 * x3) / 4          (mean kernel)
#
# with s_c = sigmoid(up[m, c * HS + h]) and x_c = xn[m, c * HS + h] in FP32,
# stored as BF16. _hc_up_gate_mix keeps the gate of a [BLOCK_M, 4 * BLOCK_H]
# tile in registers: tile column j holds stream j // BLOCK_H, feature
# tile_h * BLOCK_H + j % BLOCK_H, so one dot over the rank produces all four
# streams of BLOCK_H features. The accumulator is rounded to the output dtype,
# as the GEMM's store rounds it, and the mean kernel's arithmetic follows in
# its order, so the [M, 4 * HS] gate never goes through memory.
#
# Launch: grid (cdiv(rows, BLOCK_M) * HS / BLOCK_H,), BLOCK_M 64, BLOCK_H 32,
# BLOCK_K 32, GROUP_M 8, num_warps 4, num_stages 4. lowrank [rows, RANK],
# w_up [4 * HS, RANK], xn [rows, 4 * HS] and out [rows, HS] are contiguous.
import triton
import triton.language as tl


@triton.jit
def _hc_up_gate_mix(
    lowrank,
    w_up,
    xn,
    out,
    rows,
    HS: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    BLOCK_N: tl.constexpr = 4 * BLOCK_H
    NUM_H: tl.constexpr = HS // BLOCK_H
    pid = tl.program_id(0)
    num_m = tl.cdiv(rows, BLOCK_M)
    # GROUP_M row tiles share the sweep over feature tiles (lowrank reuse).
    group = GROUP_M * NUM_H
    first_m = (pid // group) * GROUP_M
    group_rows = tl.minimum(num_m - first_m, GROUP_M)
    tile_m = first_m + (pid % group) % group_rows
    tile_h = (pid % group) // group_rows
    offs_m = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    gate_cols = (cols // BLOCK_H) * HS + tile_h * BLOCK_H + cols % BLOCK_H
    offs_k = tl.arange(0, BLOCK_K)
    row_mask = offs_m < rows
    acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
    for k in range(0, RANK, BLOCK_K):
        a = tl.load(
            lowrank + offs_m[:, None] * RANK + (k + offs_k)[None, :],
            mask=row_mask[:, None],
            other=0.0,
        )
        w = tl.load(w_up + gate_cols[None, :] * RANK + (k + offs_k)[:, None])
        acc = tl.dot(a, w, acc)
    gate = tl.sigmoid(acc.to(out.dtype.element_ty).to(tl.float32))
    x = tl.load(
        xn + offs_m[:, None] * (4 * HS) + gate_cols[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    gated = gate * x
    # [BLOCK_M, 4, BLOCK_H] -> the four streams as [BLOCK_M, BLOCK_H] tiles.
    gated = tl.permute(tl.reshape(gated, (BLOCK_M, 4, BLOCK_H)), (0, 2, 1))
    even, odd = tl.split(tl.reshape(gated, (BLOCK_M, BLOCK_H, 2, 2)))
    g0, g2 = tl.split(even)
    g1, g3 = tl.split(odd)
    total = ((g0 + g1) + g2) + g3
    offs_h = tile_h * BLOCK_H + tl.arange(0, BLOCK_H)
    tl.store(out + offs_m[:, None] * HS + offs_h[None, :], total / 4.0, mask=row_mask[:, None])
