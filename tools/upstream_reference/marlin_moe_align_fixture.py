#!/usr/bin/env python3
"""Marlin MoE alignment reference (int32[2] counts) for the native kernel test.

  marlin_moe_align_fixture.py <out.safetensors> [--device N]

Without an expert map, fused_marlin_moe aligns the
routed ids with return_inactive_prefix_count=True from one of three
producers: moe_align_single_token at M == 1, the Triton
moe_align_small_numel for at most 64 routed entries, and the JIT
MoeAlignBlockSizeKernel<int32_t, true, false, false> above that. This runs
SGLang's own wrappers on DeepSeek V4's routing shape (256 experts, top 6,
fused_marlin_moe's block size for M) and saves case<i>.{ids,block} and the
outputs case<i>.{sorted,experts,count}. Rows across one expert's blocks are
placed by atomics, so the native qvac_grid_marlin_moe_align_smoke compares
the counts, the block experts and each expert's row set.
"""

from __future__ import annotations

import argparse

import torch
from safetensors.torch import save_file

from sglang.kernels.ops.moe.moe_align_single_token import moe_align_single_token
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)

EXPERTS, TOPK = 256, 6


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    tensors = {}
    for index, m in enumerate((1, 5, 10, 11, 48, 100, 2048, 8192)):
        g = torch.Generator(device=device).manual_seed(index)
        ids = torch.stack([torch.randperm(EXPERTS, device=device, generator=g)[:TOPK]
                           for _ in range(m)]).to(torch.int32)
        for block in (8, 16, 32, 48, 64):  # fused_marlin_moe's choice
            if m * TOPK / EXPERTS / block < 0.9:
                break
        if m == 1:
            sorted_ids, experts, count = moe_align_single_token(
                ids, block, return_inactive_prefix_count=True)
        else:
            sorted_ids, experts, count = moe_align_block_size(
                ids, block, EXPERTS, return_inactive_prefix_count=True)
        torch.cuda.synchronize()
        prefix = f"case{index}."
        tensors[prefix + "ids"] = ids.cpu()
        tensors[prefix + "block"] = torch.tensor([block], dtype=torch.int32)
        tensors[prefix + "sorted"] = sorted_ids.cpu()
        tensors[prefix + "experts"] = experts.cpu()
        tensors[prefix + "count"] = count.cpu()
    save_file(tensors, args.output)
    print(f"wrote {index + 1} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
