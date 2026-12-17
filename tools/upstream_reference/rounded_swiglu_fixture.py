#!/usr/bin/env python3
"""Routed-expert SwiGLU (rounded, clamped) reference for the native kernel test.

  rounded_swiglu_fixture.py <out.safetensors> [--device N]

On SM90, fused_marlin_moe's swiglu_limit_func runs
silu_and_mul_with_activation_rounding(input, output, clamp_limit), the JIT
`rounded_activation` module built without fast math. This runs SGLang's
own swiglu_limit_func on DeepSeek V4's routed shapes (512 intermediate
columns per TP4 rank, limit 10) and on every BF16 bit pattern as gate and
as up, and saves case<i>.{input,limit} and case<i>.output. The native
qvac_grid_rounded_swiglu_smoke must reproduce the output bit for bit.
"""

from __future__ import annotations

import argparse

import torch
from safetensors.torch import save_file

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import swiglu_limit_func


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    inputs = []
    for rows in (6, 48, 600, 49152):
        g = torch.Generator(device=device).manual_seed(rows)
        inputs.append((torch.randn(rows, 1024, device=device, generator=g) * 6).to(torch.bfloat16))
    # Every BF16 pattern as gate (up random) and as up (gate random).
    patterns = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16).view(
        torch.bfloat16).view(128, 512)
    g = torch.Generator(device=device).manual_seed(7)
    other = (torch.randn(128, 512, device=device, generator=g) * 6).to(torch.bfloat16)
    inputs.append(torch.cat([patterns, other], 1).contiguous())
    inputs.append(torch.cat([other, patterns], 1).contiguous())
    tensors = {}
    for index, x in enumerate(inputs):
        out = torch.empty(x.shape[0], x.shape[1] // 2, dtype=x.dtype, device=device)
        swiglu_limit_func(out, x, 10.0)
        torch.cuda.synchronize()
        tensors[f"case{index}.input"] = x.cpu()
        tensors[f"case{index}.limit"] = torch.tensor([10.0])
        tensors[f"case{index}.output"] = out.cpu()
    save_file(tensors, args.output)
    print(f"wrote {len(inputs)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
