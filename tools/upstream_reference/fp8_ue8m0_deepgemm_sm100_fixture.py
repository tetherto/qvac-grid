#!/usr/bin/env python3
"""SM100 UE8M0 DeepGEMM block-FP8 linear reference outputs for the native test.

  fp8_ue8m0_deepgemm_sm100_fixture.py <out.safetensors> [--device N]

On SM100-family GPUs a block-FP8 checkpoint with fp32 scales and [128, 128]
weight blocks (GLM-5.3, DeepSeek V3.2) runs through DeepGEMM with UE8M0
scales. The weight is dequantized to BF16 and requantized with power-of-two
scales, packed MN-major; the activation is quantized per token and 128
columns with column-major, TMA-aligned UE8M0 scales; the GEMM is the 1D1D
kernel. This runs those steps on seeded inputs for GLM-5.3's rank-local
block-FP8 linears at TP4 and TP8 and saves per shape
shape<j>.{weight, weight_scale, req_weight, req_scale} and per case
case<i>.{shape, input, q, scale, output, reference, reference_q}:
`reference` is the fp32 product of the input and the dequantized original
checkpoint weight, `reference_q` the fp32 product of the quantized operands.
Packed scales are saved as their values (contiguous); the native test checks
the strides itself.
"""

from __future__ import annotations

import argparse
import os

# One GEMM per shape here; skip DeepGEMM's all-M pre-compile.
os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8  # noqa: E402
from sglang.srt.layers import deep_gemm_wrapper  # noqa: E402
from sglang.srt.layers.quantization.fp8_utils import (  # noqa: E402
    block_quant_dequant,
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    requant_weight_ue8m0,
)

# GLM-5.3 (hidden 6144, q_lora 2048, kv_lora 512, rope 64, 64 heads,
# qk_nope 192 + qk_rope 64, v_head 256, dense intermediate 12288, one shared
# expert of 2048) rank-local block-FP8 linears (N, K).
SHAPES = (
    # TP-independent: fused_qkv_a_proj_with_mqa, indexer wk
    (2624, 6144), (128, 6144),
    # TP4: q_b_proj (= indexer wq_b), kv_b_proj, o_proj, dense gate_up and
    # down, shared-expert gate_up and down
    (4096, 2048), (7168, 512), (6144, 4096), (6144, 6144), (6144, 3072),
    (1024, 6144), (6144, 512),
    # TP8: q_b_proj, kv_b_proj, o_proj, dense gate_up and down, shared gate_up
    (2048, 2048), (3584, 512), (6144, 2048), (3072, 6144), (6144, 1536), (512, 6144),
)
TOKENS = (1, 4, 37, 128, 513, 2048)


def unpack_ue8m0(packed: torch.Tensor, groups: int) -> torch.Tensor:
    """Packed UE8M0 scales [MN, ceil(G/4)] int32 as fp32 [MN, G]."""
    rows = packed.shape[0]
    # A fresh row-major copy: contiguous() keeps the strides of size-1 dims.
    row_major = torch.empty(packed.shape, dtype=packed.dtype, device=packed.device)
    exponents = row_major.copy_(packed).view(torch.uint8).view(rows, -1)[:, :groups]
    return (exponents.to(torch.int32) << 23).view(torch.float32)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    assert deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0, "needs an SM100-family GPU with DeepGEMM"
    tensors = {}
    index = 0
    for shape_index, (n, k) in enumerate(SHAPES):
        generator = torch.Generator(device=device).manual_seed(2000 + shape_index)
        weight = (torch.randn(n, k, device=device, generator=generator) * 100).clamp(
            -448, 448).to(torch.float8_e4m3fn)
        # fp32 checkpoint scales (not powers of two) over a few magnitudes.
        weight_scale = (torch.rand(n // 128 if n % 128 == 0 else n // 128 + 1, k // 128,
                                   device=device, generator=generator) + 0.05) * 1e-4
        req_weight, req_scale = requant_weight_ue8m0(weight, weight_scale, [128, 128])
        assert req_scale.dtype == torch.int32 and req_scale.stride(0) == 1
        dequant = block_quant_dequant(weight, weight_scale, [128, 128], torch.float32)
        req_dequant = req_weight.float() * unpack_ue8m0(req_scale, k // 128).repeat_interleave(
            128, dim=-1)
        prefix = f"shape{shape_index}."
        tensors[prefix + "weight"] = weight.cpu()
        tensors[prefix + "weight_scale"] = weight_scale.cpu()
        tensors[prefix + "req_weight"] = req_weight.cpu()
        tensors[prefix + "req_scale"] = req_scale.contiguous().cpu()
        for m in TOKENS:
            x = torch.randn(m, k, device=device, generator=generator)
            x = x * torch.pow(10.0, torch.rand(m, 1, device=device, generator=generator) * 3 - 1)
            outliers = torch.rand(m, k, device=device, generator=generator) < 0.002
            x = torch.where(outliers, x * 40, x).to(torch.bfloat16).contiguous()
            q, scale = sglang_per_token_group_quant_fp8(
                x, 128, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
            assert scale.dtype == torch.int32
            output = deepgemm_w8a8_block_fp8_linear_with_fallback(
                x, req_weight, [128, 128], req_scale)
            reference = x.float() @ dequant.T
            # The fp32 product of the quantized operands.
            reference_q = (q.float() * unpack_ue8m0(scale, k // 128).repeat_interleave(
                128, dim=-1)) @ req_dequant.T
            torch.cuda.synchronize()
            prefix = f"case{index}."
            tensors[prefix + "shape"] = torch.tensor([shape_index], dtype=torch.int32)
            tensors[prefix + "input"] = x.cpu()
            tensors[prefix + "q"] = q.cpu()
            tensors[prefix + "scale"] = scale.contiguous().cpu()
            tensors[prefix + "output"] = output.cpu()
            tensors[prefix + "reference"] = reference.cpu()
            tensors[prefix + "reference_q"] = reference_q.cpu()
            index += 1
    save_file(tensors, args.output)
    print(f"wrote {len(SHAPES)} shapes, {index} cases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
