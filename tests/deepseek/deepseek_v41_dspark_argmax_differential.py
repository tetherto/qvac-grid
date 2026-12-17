#!/usr/bin/env python3
"""SGLang DSpark greedy-accept argmax (sampling.argmax) against the native package kernel."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SOURCES = ('python/sglang/kernels/ops/sampling/__init__.py',
           'python/sglang/kernels/ops/sampling/argmax_jit.py',
           'python/sglang/kernels/jit/csrc/sampling/argmax.cuh',
           'python/sglang/kernels/ops/speculative/dspark/dspark_accept.py')


def accept_dispatch(source):
    """dspark_accept's greedy accept resolves target_predict with sampling.argmax."""
    tree = ast.parse(source)
    assert any(isinstance(n, ast.ImportFrom) and n.module == 'sglang.kernels.ops.sampling'
               and any(a.name == 'argmax' and a.asname == 'sampling_argmax' for a in n.names)
               for n in tree.body), 'DSpark accept no longer imports sampling.argmax'
    for name in ('accept_greedy', 'accept_greedy_triton'):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'sampling_argmax'
                   and [ast.unparse(a) for a in n.args] == ['target_logits'] for n in ast.walk(fn)), name


def main():
    package = Path(os.environ.get('QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE', '/missing'))
    upstream = Path(os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE', '/missing'))
    if not (package / 'manifest.json').is_file() or not (upstream / SOURCES[0]).is_file():
        print('QVAC_GRID_TEST_SKIPPED: V41 package and pinned upstream source required')
        return 77
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if not venv or not Path(venv, 'bin/python').is_file():
        return 77
    if Path(sys.prefix).resolve() != Path(venv).resolve():
        return subprocess.run([str(Path(venv, 'bin/python')), *sys.argv]).returncode
    hashes = {}
    for rel in SOURCES:
        pinned = subprocess.check_output(['git', '-C', str(upstream), 'show', f'{PIN}:{rel}'])
        if (upstream / rel).read_bytes() != pinned:
            raise RuntimeError(f'{rel} differs from pinned upstream')
        hashes[rel] = hashlib.sha256(pinned).hexdigest()
    accept_dispatch((upstream / SOURCES[3]).read_text())
    import torch
    if not torch.cuda.is_available():
        return 77
    import sglang
    if not Path(sglang.__file__).resolve().is_relative_to(upstream.resolve()):
        raise RuntimeError('the virtualenv does not import the pinned upstream checkout')
    from safetensors.torch import save_file
    from sglang.kernels.ops.sampling import argmax as sampling_argmax
    from sglang.kernels.ops.sampling.argmax_jit import can_argmax
    torch.manual_seed(173)
    values, cases = {}, []
    shapes = [(n, 129280, 1, 'f32') for n in (1, 4, 16, 64, 65, 128, 384, 385)]
    shapes += [(64, 4095, 1, 'f32'), (64, 4096, 1, 'f32'),
               (65, 65535, 1, 'f32'), (65, 65536, 1, 'f32'),
               (4, 65536, 1, 'bf16'), (4, 65536, 1, 'f16'), (4, 65536, 2, 'f32')]
    dtypes = dict(f32=torch.float32, bf16=torch.bfloat16, f16=torch.float16)
    # Row padding 16 keeps every row on the kernel's vector alignment; 7 does
    # not, so those rows take the torch.argmax path.
    for rows, cols, stride, dtype in shapes:
        for pad in (16, 7):
            name = str(len(cases))
            jit = None
            for iteration in range(4):
                storage = torch.randn(rows, cols * stride + pad, device='cuda', dtype=dtypes[dtype])
                x = storage[:, :cols * stride:stride]
                x[:, iteration] = 101
                x[:, -1] = 101
                if iteration == 3:
                    # NaN never wins in the kernel and always wins in torch.argmax.
                    x[0, cols // 2] = float('nan')
                jit = can_argmax(x) if jit is None else jit
                assert can_argmax(x) == jit
                key = f'{name}.{iteration}.'
                values[key + 'x'] = storage.cpu()
                values[key + 'expected'] = sampling_argmax(x).cpu()
            cases.append({'name': name, 'rows': rows, 'cols': cols, 'stride': stride,
                          'dtype': dtype, 'jit': jit})
    assert any(c['jit'] for c in cases) and not all(c['jit'] for c in cases)
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        save_file(values, str(Path(directory, 'model.safetensors')))
        Path(directory, 'cases.json').write_text(json.dumps(cases))
        Path(directory, 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {name: 'model.safetensors' for name in values}}))
        print(json.dumps(dict(pin=PIN, source_sha256=hashes,
                              kernel_cases=sum(c['jit'] for c in cases), cases=len(cases))), flush=True)
        return subprocess.run([sys.argv[1], directory, str(package / 'manifest.json'), str(package)]).returncode


if __name__ == '__main__':
    sys.exit(main())
