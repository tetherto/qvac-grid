# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import triton
import triton.language as tl


# Adapted from vLLM 0.34.0 sparse_attn_indexer._upcast_logits_kernel (Apache-2.0).
# Candidate consumers exclude masked tokens in the same pass.
@triton.jit
def _upcast_paged_index_logits(src, dst, row_ends, stride, keep, keep_stride,
                              HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    end = tl.load(row_ends + row)
    for start in range(tl.program_id(1) * BLOCK, end, tl.num_programs(1) * BLOCK):
        offs = start + tl.arange(0, BLOCK)
        valid = offs < end
        vals = tl.load(src + row * stride + offs, mask=valid, other=0).to(tl.float32)
        if HAS_MASK:
            admitted = tl.load(keep + row * keep_stride + offs, mask=valid, other=0)
            vals = tl.where(admitted, vals, -float("inf"))
        tl.store(dst + row * stride + offs, vals, mask=valid)
