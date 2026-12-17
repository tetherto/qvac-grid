#!/usr/bin/env python3
"""Record SGLang block-FP8 linears, or run recording plus native replay.

The reference environment is read-only; caches and fixtures use --out.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402


def dense_shapes(config, tp):
    """(N, K) of the dense attention projections of a DeepSeek V4 config at TP `tp`."""
    c = config.get("text_config", config)
    h, q, d = c["hidden_size"], c["q_lora_rank"], c["head_dim"]
    heads, groups, o = c["num_attention_heads"], c["o_groups"], c["o_lora_rank"]
    assert heads % tp == 0 and groups % tp == 0
    # wq_a and wkv (also fused), wq_b, wo_a, wo_b.
    return sorted({(q, h), (d, h), (q + d, h), (heads * d // tp, q),
                   (groups * o // tp, heads * d // groups), (h, groups * o // tp),
                   (c["index_n_heads"] * c["index_head_dim"] // tp, q)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--venv', type=Path)
    p.add_argument('--native')
    p.add_argument('--manifest')
    p.add_argument('--artifacts')
    p.add_argument('--device', default='0')
    p.add_argument('--config', type=Path)
    p.add_argument('--tp', type=int, default=8)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.venv:
        python = a.venv / 'bin/python'
        if not python.is_file():
            print('QVAC_GRID_TEST_SKIPPED: upstream venv missing')
            return
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(a.out.resolve()),
                   CUDA_DISABLE_PTX_JIT='1', DG_JIT_CACHE_DIR=str(a.out.resolve() / 'deepgemm'),
                   SGLANG_JIT_CACHE_DIR=str(a.out.resolve() / 'sglang'),
                   TRITON_CACHE_DIR=str(a.out.resolve() / 'triton'),
                   XDG_CACHE_HOME=str(a.out.resolve() / 'cache'),
                   SGLANG_JIT_DEEPGEMM_PRECOMPILE='0')
        cmd = [str(python), __file__, '--out', str(a.out), '--tp', str(a.tp), '--device', a.device]
        if a.config:
            cmd += ['--config', str(a.config)]
        subprocess.run(cmd, env=env, check=True)
        subprocess.run([a.native, a.manifest, a.artifacts, a.device, str(a.out)], env=env, check=True)
        return
    import torch
    torch.cuda.set_device(int(a.device))
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.quantization.fp8_utils import (
        _deepgemm_block_fp8_supported, _ue8m0_deepgemm_skips_block32,
        deepgemm_w8a8_block_fp8_linear_with_fallback)
    from sglang.srt.layers.quantization import fp8_utils
    source = Path(fp8_utils.__file__)
    revision = subprocess.run(['git', '-C', str(source.parent), 'rev-parse', 'HEAD'],
                              capture_output=True, text=True)
    expected = SGLANG_COMMIT
    if revision.returncode == 0 and revision.stdout.strip() != expected:
        raise RuntimeError('reference checkout does not match pinned SGLang ' + expected)
    metadata = {'upstream_revision': revision.stdout.strip() if revision.returncode == 0 else None,
                'fp8_utils_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'sgl_deep_gemm': importlib.metadata.version('sgl-deep-gemm'),
                'triton': importlib.metadata.version('triton'),
                'torch': torch.__version__, 'tp': a.tp,
                'device': torch.cuda.get_device_name(),
                'scale_ue8m0': deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0}
    (a.out / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    assert not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    # DeepSeek-V4.1-Flash config dense projections at TP8, plus generic edges.
    if a.config:
        shapes = dense_shapes(json.loads(a.config.read_text()), a.tp)
    else:
        shapes = [(1280, 5120), (512, 5120), (1792, 5120), (4096, 1280),
                  (1024, 4096), (5120, 1024), (512, 1280)]
    shapes = sorted(set(shapes + [(8, 32), (40, 96), (64, 128), (128, 256),
                                 (256, 1024), (256, 2048), (256, 2080)]))
    torch.manual_seed(132)
    rows = []
    for block, sweep in [(32, shapes), (128, [(64, 128), (128, 256)])]:
        for n, k in sweep:
            for m in (1, 17, 65, 257):
                x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
                w = torch.randn((n, k), device='cuda').to(torch.float8_e4m3fn)
                s = torch.rand(((n+block-1)//block, k//block), device='cuda') + .01
                assert not _ue8m0_deepgemm_skips_block32([block, block], s, None)
                bias = torch.randn(n, device='cuda', dtype=torch.bfloat16)
                y = deepgemm_w8a8_block_fp8_linear_with_fallback(x, w, [block, block], s, bias=bias)
                for name, t in [('x', x), ('w', w), ('s', s), ('bias', bias), ('y', y)]:
                    t.cpu().contiguous().view(torch.uint8).numpy().tofile(a.out / f'{len(rows)}.{name}')
                rows.append((m, n, k, block))
                print('reference', rows[-1], flush=True)
    (a.out / 'cases.txt').write_text(''.join(' '.join(map(str, r))+'\n' for r in rows))
    decisions = []
    for block in (32, 128, 64):
        for n, k in [(8,32), (40,96), (64,128), (128,256), (7,32), (32,33), (128,96)]:
            for fp32 in (0, 1):
                yes = _deepgemm_block_fp8_supported((n,k), [block,block], torch.float32 if fp32 else torch.bfloat16)
                decisions.append((n,k,block,fp32,int(yes)))
    (a.out / 'decisions.txt').write_text(''.join(' '.join(map(str,r))+'\n' for r in decisions))
    print(f'{len(rows)} outputs; {len(decisions)} dispatch decisions')


if __name__ == '__main__':
    main()
