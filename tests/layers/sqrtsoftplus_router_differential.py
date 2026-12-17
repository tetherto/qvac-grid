#!/usr/bin/env python3
"""Shared router versus upstream: ordinary/token bias, ties and graph input updates."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    package = os.environ.get('QVAC_GRID_TEST_DEEPSEEK_PACKAGE')
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not package or not Path(package, 'manifest.json').is_file() or not venv or not Path(venv, 'bin/python').is_file():
        print('QVAC_GRID_TEST_SKIPPED: kernel package or upstream virtualenv missing')
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([str(Path(venv, 'bin/python')), *sys.argv]).returncode
    import torch
    from safetensors.torch import save_file
    if not torch.cuda.is_available():
        return 77
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    values = {}
    for (experts, topk), rows, log1p, bf16, token_bias in itertools.product(
            ((64, 6), (128, 3), (256, 6), (384, 6)), (1, 7, 33), (False, True), (False, True), (0, 1, 2)):
        key = f'{experts}.{rows}.{int(log1p)}.{int(bf16)}.{token_bias}'
        bias = (torch.cos(torch.arange(experts, device='cuda') * .17) * .1).to(
            torch.bfloat16 if bf16 else torch.float32)
        alt = -bias if token_bias else None
        values[key + '.bias'] = bias.cpu()
        if token_bias:
            values[key + '.alt'] = alt.cpu()
        for iteration in range(3):
            prefix = key + '.' + str(iteration)
            logits = (torch.sin(torch.arange(rows * experts, device='cuda') * (.31 + iteration)) * 30).view(rows, experts)
            if iteration == 1:
                logits.zero_()  # ties in score, including quantized bias ties
            logits[0, 0] = -float('inf')
            logits[0, 1] = -0.0
            ids = ((torch.arange(rows, device='cuda') + iteration) % 2 + 41).to(
                torch.int32 if token_bias == 1 else torch.int64) if token_bias else None
            weights, selected = moe_fused_gate(logits, bias, topk, scoring_func='sqrtsoftplus',
                renormalize=True, routed_scaling_factor=1.5, apply_routed_scaling_factor_on_output=True,
                sqrtsoftplus_log1p=log1p, input_ids=ids, bias_alt=alt,
                bias_alt_token_id=42 if token_bias else None, renormalize_epsilon=1e-20 if token_bias else 0.0)
            for suffix, tensor in [('logits', logits), ('weights', weights), ('ids', selected)]:
                values[prefix + '.' + suffix] = tensor.cpu()
            if token_bias:
                values[prefix + '.input'] = ids.cpu()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        save_file(values, str(Path(directory) / 'model.safetensors'))
        (Path(directory) / 'model.safetensors.index.json').write_text(json.dumps(
            {'weight_map': {name: 'model.safetensors' for name in values}}))
        subprocess.run([sys.argv[1], directory, package], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
