#!/usr/bin/env python3
"""Tune a real NVFP4 GEMM, then require reuse in a fresh Python process.

Exercises the profiling-policy persistence built into the FlashInfer release
that kernels/specs/flashinfer_jit_modules.json names: a cold-L2 tuning result
must be reused after restart instead of retuned.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def pinned_flashinfer():
    return json.loads((ROOT / 'kernels/specs/flashinfer_jit_modules.json').read_text())[
        'flashinfer_version']


def worker(directory, phase):
    import torch
    import flashinfer
    module = importlib.import_module('flashinfer.autotuner.autotuner')
    assert importlib.metadata.version('flashinfer-python') == pinned_flashinfer()
    torch.manual_seed(1234)
    x = torch.randn(128, 256, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
    sx, sw = (448 * 6) / x.float().abs().max(), (448 * 6) / w.float().abs().max()
    xq, xs = flashinfer.nvfp4_quantize(x, sx)
    wq, ws = flashinfer.nvfp4_quantize(w, sw)
    profiles = []
    original = module.AutoTuner._profile_single_kernel

    def observe(self, runner, inputs, tactic, *args, **kwargs):
        elapsed = original(self, runner, inputs, tactic, *args, **kwargs)
        profiles.append(dict(runner=type(runner).__name__, tactic=repr(tactic), milliseconds=elapsed))
        assert math.isfinite(elapsed) and elapsed > 0
        return elapsed

    module.AutoTuner._profile_single_kernel = observe
    with flashinfer.autotune(cache=str(directory / 'cache.json')):
        y = flashinfer.mm_fp4(xq, wq.T, xs, ws.T, 1 / (sx * sw),
                             torch.bfloat16, backend='cutlass')
    torch.cuda.synchronize()
    assert bool(torch.isfinite(y).all())
    output_hash = hashlib.sha256(y.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
    cache = json.loads((directory / 'cache.json').read_text())
    result = dict(phase=phase, profiles=profiles, output_sha256=output_hash,
                  choices={key: value for key, value in cache.items() if not key.startswith('_')},
                  autotuner_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                  torch=torch.__version__, flashinfer=flashinfer.__version__,
                  device=torch.cuda.get_device_name())
    (directory / f'{phase}.json').write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        default=os.environ.get('QVAC_GRID_TEST_POLICY_CACHE'))
    parser.add_argument('--phase', choices=['prime', 'reload'])
    args = parser.parse_args()
    if args.output is None:
        print('QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_POLICY_CACHE to a new evidence directory')
        return
    if args.phase:
        worker(args.output, args.phase)
        return
    try:
        import torch
        module = importlib.import_module('flashinfer.autotuner.autotuner')
    except ImportError:
        print('QVAC_GRID_TEST_SKIPPED: requires torch and flashinfer-python')
        return
    if importlib.metadata.version('flashinfer-python') != pinned_flashinfer():
        print(f'QVAC_GRID_TEST_SKIPPED: requires the pinned flashinfer-python {pinned_flashinfer()}')
        return
    if not torch.cuda.is_available():
        print('QVAC_GRID_TEST_SKIPPED: requires a CUDA device')
        return
    args.output.mkdir(parents=True, exist_ok=False)
    for phase in ('prime', 'reload'):
        command = [sys.executable, __file__, '--output', str(args.output), '--phase', phase]
        with (args.output / f'{phase}.log').open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    prime, reload = [json.loads((args.output / f'{phase}.json').read_text())
                     for phase in ('prime', 'reload')]
    assert prime['profiles'], 'first process did not profile candidates'
    assert not reload['profiles'], 'second process unexpectedly retuned persisted policy'
    assert prime['choices'] and prime['choices'] == reload['choices'], 'tactic choices changed'
    assert prime['output_sha256'] == reload['output_sha256'], 'outputs changed after restart'
    result = dict(status='pass', profiles=len(prime['profiles']), reload_profiles=0,
                  choices=len(prime['choices']), output_sha256=prime['output_sha256'])
    (args.output / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
