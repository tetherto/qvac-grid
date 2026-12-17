# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: SGLang contributors
# SPDX-FileCopyrightText: 2026 Tether Data, S.A. de C.V.
"""Finalize grouped expert outputs and a shared expert shard in one store."""
import triton
import triton.language as tl


@triton.jit
def _finalize_shared(down, permutation, weights, shared, output,
                     HIDDEN: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    acc = tl.full((BLOCK,), 0, tl.float32)
    for k in tl.static_range(TOP_K):
        source = tl.load(permutation + row * TOP_K + k).to(tl.int64)
        weight = tl.load(weights + row * TOP_K + k)
        if source >= 0:
            value = tl.load(down + source * HIDDEN + cols, mask, 0).to(tl.float32)
            acc = tl.fma(value, weight, acc)
    # Humming stores the routed BF16 partial before ATen adds the shared shard.
    partial = acc.to(tl.bfloat16).to(tl.float32)
    shard = tl.load(shared + row * HIDDEN + cols, mask, 0).to(tl.float32)
    tl.store(output + row * HIDDEN + cols, partial + shard, mask)
