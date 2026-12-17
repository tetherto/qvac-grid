#!/usr/bin/env python3
"""UE8M0 block-FP8 linear reference outputs for the native kernel test.

  fp8_ue8m0_linear_fixture.py <out.safetensors> [--device N]

A `scale_fmt: ue8m0` checkpoint with [128, 128] weight blocks (DeepSeek V4)
runs Fp8LinearMethod's DeepGEMM path with act_scale_ue8m0 on SM90
(fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback): the
activation is quantized by sglang_per_token_group_quant_fp8(scale_ue8m0=True)
into fp32 power-of-two row-major scales (the JIT
per_token_group_quant_8bit_v2 kernel), and DeepGEMM's fp8_gemm_nt consumes
them. This runs SGLang's own function on seeded inputs for DeepSeek V4's
TP4 and V4.1 TP8 block-FP8 shapes and saves, per case, the inputs case<i>.{input,weight,
weight_scale} and the outputs case<i>.{q,scale,output} (and the old exact
scales, case<i>.exact_scale, for reference). The native
qvac_grid_fp8_ue8m0_linear_smoke must reproduce q, scale and output bit for
bit.
"""

from __future__ import annotations

import argparse
import os

# One GEMM per shape here; skip DeepGEMM's all-M pre-compile.
os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import (  # noqa: E402
    deepgemm_w8a8_block_fp8_linear_with_fallback,
)

# DeepSeek-V4-Flash TP4 rank-local block-FP8 linears (N, K): wqkv_a, wq_b and
# indexer.wq_b, wo_b, shared-expert gate_up and down.
SHAPES = ((1536, 4096, 128), (8192, 1024, 128), (4096, 2048, 128),
          (1024, 4096, 128), (4096, 512, 128),
          # BF16 group32 uses the trait quantizer. Include V4.1
          # projections and its K=288 shared-expert down projection.
          (1792, 5120, 32), (5120, 1024, 32), (5120, 288, 32))
TOKENS = (1, 3, 8, 37, 128, 513, 2048)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    tensors = {}
    index = 0
    for shape_index, (n, k, group_size) in enumerate(SHAPES):
        generator = torch.Generator(device=device).manual_seed(1000 + shape_index)
        weight = (torch.randn(n, k, device=device, generator=generator) * 0.5).to(
            torch.float8_e4m3fn)
        # Checkpoint block scales are powers of two (scale_fmt ue8m0).
        exponents = torch.randint(-12, -4, (n // group_size, k // group_size), device=device,
                                  generator=generator)
        weight_scale = torch.pow(2.0, exponents.to(torch.float32))
        for m in (TOKENS if group_size == 128 else (1, 6, 33, 257)):
            # Activations over several magnitudes, with a few outliers, so the
            # rounded scales differ from the exact ones.
            x = torch.randn(m, k, device=device, generator=generator)
            x = x * torch.pow(10.0, torch.rand(m, 1, device=device, generator=generator) * 3 - 1)
            outliers = torch.rand(m, k, device=device, generator=generator) < 0.002
            x = torch.where(outliers, x * 40, x).to(torch.bfloat16).contiguous()
            q, scale = sglang_per_token_group_quant_fp8(x, group_size, scale_ue8m0=True)
            _, exact_scale = sglang_per_token_group_quant_fp8(
                x, group_size, column_major_scales=True, scale_tma_aligned=True)
            output = deepgemm_w8a8_block_fp8_linear_with_fallback(
                x, weight, [group_size, group_size], weight_scale, act_scale_ue8m0=True)
            torch.cuda.synchronize()
            assert scale.dtype == torch.float32 and scale.is_contiguous()
            assert not torch.equal(scale, exact_scale.contiguous()), "no rounded scales"
            prefix = f"case{index}."
            tensors[prefix + "input"] = x.cpu()
            tensors[prefix + "weight"] = weight.cpu()
            tensors[prefix + "weight_scale"] = weight_scale.cpu()
            tensors[prefix + "q"] = q.cpu()
            tensors[prefix + "scale"] = scale.cpu()
            tensors[prefix + "exact_scale"] = exact_scale.contiguous().cpu()
            tensors[prefix + "output"] = output.cpu()
            index += 1
    save_file(tensors, args.output)
    print(f"wrote {index} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
