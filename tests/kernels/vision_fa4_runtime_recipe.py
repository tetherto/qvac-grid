#!/usr/bin/env python3
"""Export/load SGLang's varlen FA4 and replay its exact native call ABI."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PIN = SGLANG_COMMIT


def main():
    source = os.environ.get('QVAC_GRID_TEST_UPSTREAM_SOURCE')
    config = os.environ.get('QVAC_GRID_TEST_VISION_CONFIG')
    if not source or not config:
        print('QVAC_GRID_TEST_SKIPPED: provide pinned source and vision config')
        return 77
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        print('QVAC_GRID_TEST_SKIPPED: claimed SM10x GPU required')
        return 77
    import tvm_ffi
    source = Path(source)
    conf = json.loads(Path(config).read_text())
    conf = conf.get('vision_config', conf)
    tp = int(os.environ.get('QVAC_GRID_TEST_VISION_TP', '1'))
    heads = conf.get('num_heads', conf.get('num_attention_heads'))
    if not heads or tp <= 0 or heads % tp:
        raise ValueError('vision heads must divide the requested TP size')
    dim = conf['hidden_size'] // heads
    local = heads // tp
    output = Path(os.environ['QVAC_GRID_MM_EVIDENCE_DIR'])
    output.mkdir(parents=True, exist_ok=False)
    lengths = [64, 80]
    # FA4's SM10x compile key: q_stage 2 once packed rows exceed tile_m.
    p = dict(query_heads=local, kv_heads=local, head_dim=dim, head_dim_v=dim,
             dtype='bfloat16', tile_m=128, q_stage=2 if max(lengths) > 128 else 1)
    strides = dict(q=[local * dim, dim, 1], k=[local * dim, dim, 1], v=[3 * local * dim, dim, 1])
    entry = dict(recipe='sglang_fa4_varlen', parameters=p)
    module_path = output / 'vision.so'
    env = dict(os.environ, QVAC_GRID_SGLANG_SOURCE_DIR=str(source))
    command = [sys.executable, str(ROOT / 'tools/aot/cute_dsl_kernels.py'),
               'compile-one', '--entry', json.dumps(entry), '--output', str(module_path)]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1200)
    (output / 'compile.log').write_text(result.stdout + result.stderr)
    result.check_returncode()
    metadata = json.loads(result.stdout.strip().splitlines()[-1])
    assert '__tvm_ffi_func' in metadata['symbols']
    ctypes.CDLL(metadata['cute_dsl_runtime'], mode=ctypes.RTLD_GLOBAL)
    native = tvm_ffi.load_module(str(module_path))
    sys.path.insert(0, str(source / 'python'))
    os.environ['SGLANG_CUTE_AOT_CACHE_DIR'] = ''
    from sglang.kernels.ops.attention.flash_attn.cute import interface as fa
    relative = 'python/sglang/kernels/ops/attention/flash_attn/cute/interface.py'
    assert Path(fa.__file__).resolve() == (source / relative).resolve()
    assert (source / relative).read_bytes() == subprocess.check_output(
        ['git', '-C', str(source), 'show', PIN + ':' + relative])
    torch.manual_seed(1234)
    tensors = [torch.empty_strided((sum(lengths), local, dim), strides[name],
        dtype=torch.bfloat16, device='cuda').normal_() for name in ('q', 'k', 'v')]
    cu = torch.tensor([0, 64, 144], dtype=torch.int32, device='cuda')
    args = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lengths),
                max_seqlen_k=max(lengths), softmax_scale=dim ** -.5, causal=False)
    fa._flash_attn_fwd.compile_cache.clear()
    with torch.inference_mode():
        expected = fa.flash_attn_varlen_func(*tensors, **args)
        captured = []
        class Replay:
            def __call__(self, *values):
                captured.append(values)
                native.func(*values)
        cache = fa._flash_attn_fwd.compile_cache.cache
        assert len(cache) == 1
        for key in cache:
            cache[key] = Replay()
        actual = fa.flash_attn_varlen_func(*tensors, **args)
    torch.cuda.synchronize()
    # Vendored FA4's low-level API returns (output, optional LSE).
    expected = expected[0] if isinstance(expected, tuple) else expected
    actual = actual[0] if isinstance(actual, tuple) else actual
    assert len(captured) == 1
    assert torch.isfinite(actual).all()
    assert torch.equal(actual, expected), (actual - expected).abs().max().item()
    report = dict(status='PASS', pin=PIN, parameters=p,
        device=torch.cuda.get_device_name(), native_arguments=len(captured[0]),
        exact_elements=actual.numel(), metadata=metadata,
        module_sha256=hashlib.sha256(module_path.read_bytes()).hexdigest())
    (output / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
