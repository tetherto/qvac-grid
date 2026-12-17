#!/usr/bin/env python3
"""Exercise the shared Marlin executor with V4.1 routing and padded widths.

The MoE has the V4.1 DSpark draft router shape (128 experts, top-3, hidden
5120), so its router GEMM and warp router are the package's own
specializations.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


EXPERTS, TOP_K, HIDDEN = 128, 3, 5120


def main():
    package = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package, 'manifest.json').is_file() or not venv or not Path(venv, 'bin/python').is_file():
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([str(Path(venv, 'bin/python')), *sys.argv]).returncode
    os.environ.setdefault("MAX_JOBS", "16")
    import torch
    if not torch.cuda.is_available():
        return 77
    from safetensors.torch import save_file
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_mxfp4_layer_for_marlin
    from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
    import importlib
    marlin = importlib.import_module('sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe')
    original_gemm = marlin.moe_wna16_marlin_gemm
    alignment = {}
    def capture_alignment(*args, **kwargs):
        if not kwargs['mul_topk_weights']:
            alignment.update(zip(('sorted', 'experts', 'count'), [t.clone() for t in args[10:13]]))
        return original_gemm(*args, **kwargs)
    marlin.moe_wna16_marlin_gemm = capture_alignment
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
    from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    torch.manual_seed(415)
    values = {}
    def save(prefix, **kwargs):
        values.update({prefix+k: v.detach().cpu().contiguous() for k, v in kwargs.items()})
    for label, n, k in [('model_router', 384, 5120), ('v4_router', 256, 4096)]:
        real_gate = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)*0.01
        save(label+'.', gate=real_gate)
        for rows in [1, 7, 16]:
            x = torch.randn(rows, k, device='cuda', dtype=torch.bfloat16)
            save(f'{label}.{rows}.', x=x, output=tiny_gemm_bf16(x, real_gate, out_dtype=torch.float32))
    for intermediate in [256, 288, 384]:
        p = f'{intermediate}.'
        layer = torch.nn.Module()
        for name, shape in [('w13_weight', (EXPERTS, 2*intermediate, HIDDEN//2)), ('w2_weight', (EXPERTS, HIDDEN, intermediate//2))]:
            layer.register_parameter(name, torch.nn.Parameter(torch.randint(-128, 128, shape, device='cuda', dtype=torch.int8), requires_grad=False))
        for name, shape in [('w13_weight_scale_inv', (EXPERTS, 2*intermediate, HIDDEN//32)), ('w2_weight_scale_inv', (EXPERTS, HIDDEN, intermediate//32))]:
            layer.register_parameter(name, torch.nn.Parameter(torch.full(shape, 120, device='cuda', dtype=torch.uint8).view(torch.float8_e8m0fnu), requires_grad=False))
        logical = {k: getattr(layer, k).detach().clone() for k in
                   ('w13_weight', 'w2_weight', 'w13_weight_scale_inv', 'w2_weight_scale_inv')}
        prepare_moe_mxfp4_layer_for_marlin(layer)
        gate = torch.randn(EXPERTS, HIDDEN, device='cuda', dtype=torch.bfloat16)*0.1
        bias = torch.randn(EXPERTS, device='cuda')*0.01
        up = torch.randn(2*intermediate, HIDDEN, device='cuda', dtype=torch.bfloat16)*0.03
        down = torch.randn(HIDDEN, intermediate, device='cuda', dtype=torch.bfloat16)*0.03
        save(p, gate=gate, bias=bias, up=up, down=down, w13=logical['w13_weight'], w2=logical['w2_weight'],
             s13=logical['w13_weight_scale_inv'], s2=logical['w2_weight_scale_inv'],
             pw13=layer.w13_weight, pw2=layer.w2_weight, ps13=layer.w13_weight_scale, ps2=layer.w2_weight_scale)
        for rows in [1, 7, 33, 129]:
            x = torch.randn(rows, HIDDEN, device='cuda', dtype=torch.bfloat16)
            logits = tiny_gemm_bf16(x, gate, out_dtype=torch.float32) if rows <= 16 else linear_bf16_fp32(x, gate)
            weights, ids = moe_fused_gate(logits, bias, topk=TOP_K, scoring_func='sqrtsoftplus', renormalize=True,
                routed_scaling_factor=1.5, apply_routed_scaling_factor_on_output=True, sqrtsoftplus_log1p=True)
            routed = fused_marlin_moe(x, layer.w13_weight, layer.w2_weight, layer.w13_weight_scale,
                layer.w2_weight_scale, logits, weights, ids, num_bits=4, clamp_limit=10)
            gu = torch.nn.functional.linear(x, up)
            activated = torch.empty((rows, intermediate), device=x.device, dtype=x.dtype)
            silu_and_mul_clamp(gu, activated, 10.0)
            shared = torch.nn.functional.linear(activated, down)
            save(p+f'{rows}.', x=x, logits=logits, weights=weights, ids=ids, routed=routed, shared=shared, **alignment)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        save_file(values, str(Path(directory, 'model.safetensors')))
        Path(directory, 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in values}}))
        subprocess.run([sys.argv[1], directory, str(Path(package, 'manifest.json')), package], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
