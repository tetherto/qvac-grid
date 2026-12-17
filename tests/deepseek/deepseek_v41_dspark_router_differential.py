#!/usr/bin/env python3
"""Original MTP router weights, pinned Tiny-N GEMM, native AOT consumer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('replay', nargs='?')
    parser.add_argument('--capture-only', type=Path)
    args = parser.parse_args()
    checkpoint = Path(os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_CHECKPOINT', '/missing'))
    upstream = Path(os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE', '/missing'))
    package = Path(os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE', '/missing'))
    if not (checkpoint / 'model.safetensors.index.json').is_file() or not (package / 'manifest.json').is_file():
        return 77
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not venv or not Path(venv, 'bin/python').is_file():
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([str(Path(venv, 'bin/python')), *sys.argv]).returncode
    import torch
    if not torch.cuda.is_available():
        return 77
    from safetensors import safe_open
    from safetensors.torch import save_file
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    rel = 'python/sglang/kernels/ops/gemm/tiny_gemm.py'
    source = subprocess.check_output(['git', '-C', str(upstream), 'show', SGLANG_COMMIT + ':' + rel])
    if (upstream / rel).read_bytes() != source:
        raise RuntimeError('Tiny-N source differs from pin')
    index = json.loads((checkpoint / 'model.safetensors.index.json').read_text())['weight_map']
    config = json.loads((checkpoint / 'config.json').read_text())
    config = config.get('text_config', config)
    stages = config['num_nextn_predict_layers']
    if stages != 3:
        raise RuntimeError('fixture requires the original three-stage checkpoint')
    values = {}
    torch.manual_seed(197)
    for stage in range(stages):
        name = f'mtp.{stage}.ffn.gate.weight'
        with safe_open(checkpoint / index[name], framework='pt', device='cpu') as file:
            weight = file.get_tensor(name).to(device='cuda', dtype=torch.bfloat16)
        if list(weight.shape) != [config['dspark_n_routed_experts'], config['hidden_size']]:
            raise RuntimeError('draft gate checkpoint shape differs')
        values[f'stage.{stage}.gate'] = weight.cpu()
        for rows in (1, 5, 6, 16):
            x = torch.randn(rows, weight.shape[1], device='cuda', dtype=torch.bfloat16)
            expected = tiny_gemm_bf16(x, weight, out_dtype=torch.float32)
            key = f'stage.{stage}.{rows}.'
            values[key + 'x'] = x.cpu()
            values[key + 'output'] = expected.cpu()

    def write(directory):
        directory.mkdir(parents=True, exist_ok=True)
        save_file(values, str(directory / 'model.safetensors'))
        (directory / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {name: 'model.safetensors' for name in values}}))
        (directory / 'reference.json').write_text(json.dumps({
            'pin': SGLANG_COMMIT, 'source_sha256': hashlib.sha256(source).hexdigest(),
            'device': torch.cuda.get_device_name(), 'capability': torch.cuda.get_device_capability(),
            'checkpoint': str(checkpoint), 'router_cases': 12, 'reference_passed': True}, indent=2))

    if args.capture_only:
        write(args.capture_only)
        print('12 pinned original-MTP router references captured', flush=True)
        return 0
    if not args.replay:
        return 77
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        write(Path(directory))
        return subprocess.run([args.replay, directory, str(package / 'manifest.json'), str(package), '--dspark-router']).returncode


if __name__ == '__main__':
    sys.exit(main())
