# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: SGLang contributors
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
# qvac-grid kernel: QSA sparse decode attention that reads the selected K/V
# rows in place from the paged KV pool, split over the selected tokens.
#
# One query row (a decode token or a verify token) attends to the tokens its
# indexer selected: column j of `indices[row]` is a logical position of the
# row's request, valid when j < counts[row] and 0 <= position < seq_lens[row]
# (the columns the compacting gather packs). Its pool slot is
# req_to_token[req_indices[row], position].
#
# _qsa_sparse_decode_split: grid (rows, kv_heads, splits). Program (r, h, s)
# covers columns [s * chunk, (s + 1) * chunk) for the GROUP query heads of KV
# head h: FP32 scores q.k scaled by softmax_scale * log2(e), online softmax in
# base 2, BF16 probabilities times V accumulated in FP32. It stores the
# unnormalized accumulator and the running max and sum of its columns.
#
# _qsa_sparse_decode_merge: grid (rows, kv_heads). Rescales the splits to
# their common max in split order, divides by the total sum, rounds the
# attention output to the output dtype, then multiplies by sigmoid(gate) in
# FP32 (the gated output store), all in one pass.

import triton
import triton.language as tl


@triton.jit
def _qsa_sparse_decode_split(
    q,
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    counts,
    part_acc,
    part_ml,
    sq_m,
    sq_h,
    scale_log2,
    chunk,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    REQ_STRIDE: tl.constexpr,
    IDX_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    split = tl.program_id(2)
    splits = tl.num_programs(2)
    length = tl.load(seq_lens + row)
    req = tl.load(req_indices + row).to(tl.int64)
    count = tl.load(counts + row)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    q_values = tl.load(
        q + row * sq_m + (head * GROUP + offs_m[:, None]) * sq_h + offs_d[None, :],
        mask=(offs_m < GROUP)[:, None],
        other=0.0,
    )
    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    start = split * chunk
    end = tl.minimum(start + chunk, count)
    k_base = k + head * HEAD_DIM
    v_base = v + head * HEAD_DIM
    for block in range(start, end, BLOCK_N):
        cols = block + offs_n
        positions = tl.load(indices + row * IDX_STRIDE + cols, mask=cols < end, other=-1)
        valid = (cols < end) & (positions >= 0) & (positions < length)
        # 64-bit: slot * row width overflows int32 on a pool of a few M tokens.
        slots = tl.load(
            req_to_token + req * REQ_STRIDE + tl.where(valid, positions, 0),
            mask=valid,
            other=0,
        ).to(tl.int64)
        keys = tl.load(
            k_base + slots[None, :] * (KV_HEADS * HEAD_DIM) + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        # An FP8 pool is read as stored and computed in the query dtype.
        scores = tl.dot(q_values, keys.to(q_values.dtype)) * scale_log2
        scores = tl.where(valid[None, :], scores, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        # A row with no valid column yet keeps a finite reference.
        m_ref = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.math.exp2(m_i - m_ref)
        probabilities = tl.math.exp2(scores - m_ref[:, None])
        values = tl.load(
            v_base + slots[:, None] * (KV_HEADS * HEAD_DIM) + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = tl.dot(probabilities.to(q_values.dtype), values.to(q_values.dtype), acc * alpha[:, None])
        l_i = l_i * alpha + tl.sum(probabilities, 1)
        m_i = m_new
    part = (row * KV_HEADS + head) * splits + split
    tl.store(part_acc + part * (BLOCK_M * HEAD_DIM) + offs_m[:, None] * HEAD_DIM + offs_d[None, :], acc)
    tl.store(part_ml + part * (2 * BLOCK_M) + offs_m, m_i)
    tl.store(part_ml + part * (2 * BLOCK_M) + BLOCK_M + offs_m, l_i)


@triton.jit
def _qsa_sparse_decode_merge(
    part_acc,
    part_ml,
    gate,
    out,
    sg_m,
    sg_h,
    so_m,
    so_h,
    splits,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    first = (row * KV_HEADS + head) * splits
    m_max = tl.full([BLOCK_M], -float("inf"), tl.float32)
    for s in range(0, splits):
        m_max = tl.maximum(m_max, tl.load(part_ml + (first + s) * (2 * BLOCK_M) + offs_m))
    m_ref = tl.where(m_max == -float("inf"), 0.0, m_max)
    total = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    for s in range(0, splits):
        part = first + s
        weight = tl.math.exp2(tl.load(part_ml + part * (2 * BLOCK_M) + offs_m) - m_ref)
        total += weight * tl.load(part_ml + part * (2 * BLOCK_M) + BLOCK_M + offs_m)
        acc += weight[:, None] * tl.load(
            part_acc + part * (BLOCK_M * HEAD_DIM) + offs_m[:, None] * HEAD_DIM + offs_d[None, :]
        )
    attended = tl.where(total[:, None] > 0.0, acc / total[:, None], 0.0)
    attended = attended.to(out.dtype.element_ty).to(tl.float32)
    heads = head * GROUP + offs_m[:, None]
    mask = (offs_m < GROUP)[:, None]
    g = tl.load(gate + row * sg_m + heads * sg_h + offs_d[None, :], mask=mask, other=0.0)
    result = attended * tl.sigmoid(g.to(tl.float32))
    tl.store(out + row * so_m + heads * so_h + offs_d[None, :], result, mask=mask)
