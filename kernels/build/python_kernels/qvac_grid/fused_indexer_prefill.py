# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: SGLang contributors
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
"""Dense BF16 index scores derived from SGLang candidate_matmul and index_score_reduce.

The grouped dot and in-register reduction avoid a global per-head score tensor.
"""
import triton
import triton.language as tl


@triton.jit
def _sum_32_heads(products, ROWS: tl.constexpr, KEYS: tl.constexpr):
    # Four interleaved accumulators, each summed in increasing head order.
    lanes: tl.constexpr = ROWS * 4 * KEYS
    groups = tl.reshape(tl.permute(tl.reshape(products, (ROWS, 8, 4 * KEYS)),
                                   (0, 2, 1)), (lanes, 8))
    even, odd = tl.split(tl.reshape(groups, (lanes, 4, 2)))
    even0, even2 = tl.split(tl.reshape(even, (lanes, 2, 2)))
    odd1, odd3 = tl.split(tl.reshape(odd, (lanes, 2, 2)))
    g0, g4 = tl.split(even0)
    g2, g6 = tl.split(even2)
    g1, g5 = tl.split(odd1)
    g3, g7 = tl.split(odd3)
    partial = g0 + g1 + g2 + g3 + g4 + g5 + g6 + g7
    by_key = tl.permute(tl.reshape(partial, (ROWS, 4, KEYS)), (0, 2, 1))
    even_acc, odd_acc = tl.split(tl.reshape(by_key, (ROWS * KEYS, 2, 2)))
    a0, a2 = tl.split(even_acc)
    a1, a3 = tl.split(odd_acc)
    return tl.reshape((a0 + a1 + a2 + a3).to(tl.bfloat16), (ROWS, KEYS))


@triton.jit
def _score_32_heads(query, keys, weights, output, rows, width,
                    DIM: tl.constexpr, ROWS: tl.constexpr, KEYS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS
    col = tl.program_id(1).to(tl.int64) * KEYS + tl.arange(0, KEYS)
    head = tl.arange(0, ROWS * 32)
    dim = tl.arange(0, DIM)
    valid = row + head // 32 < rows
    q = tl.load(query + (row * 32 + head[:, None]) * DIM + dim[None, :], valid[:, None], 0)
    k = tl.load(keys + col[:, None] * DIM + dim[None, :], col[:, None] < width, 0)
    dot = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(weights + row * 32 + head, valid, 0).to(tl.float32)
    products = (tl.maximum(dot, 0.) * weight[:, None]).to(tl.bfloat16).to(tl.float32)
    scores = _sum_32_heads(products, ROWS, KEYS)
    out_row = row + tl.arange(0, ROWS)
    tl.store(output + out_row[:, None] * width + col[None, :], scores,
             (out_row[:, None] < rows) & (col[None, :] < width))
