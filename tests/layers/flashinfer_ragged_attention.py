"""Compares the ragged fresh-K/V and paged-prefix merge with FlashInfer's
wrappers and SGLang's state merge, including mixed empty prefixes.

The ragged wrapper uses backend "auto" except on SM100 (fmha_backend), so the
reference runs the backend FlashInfer resolves on this GPU (fa3 on SM90, fa2
elsewhere). The paged prefix stays on fa2, with an FP8 KV cache where the
package ships that module and a BF16 one otherwise.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def reference(root, manifest):
    import torch
    import flashinfer
    from safetensors.torch import save_file
    from sglang.srt.layers.attention.flashinfer_backend import _safe_merge_state
    torch.manual_seed(727)
    modules = {r['operation'] for r in json.loads(Path(manifest).read_text())['flashinfer_modules']}
    fp8 = 'batch_prefill_bf16_e4m3_hd256' in modules
    fmha_backend = 'fa2' if torch.cuda.get_device_capability()[0] == 10 else 'auto'
    cases = []
    for i, (extend, prefix) in enumerate([([13, 9], [0, 0]), ([7, 5], [16, 0]),
                                         ([3, 8], [128, 33])]):
        qo, full, cached, indices = [0], [0], [0], []
        for n, p in zip(extend, prefix):
            indices.extend(range(full[-1], full[-1] + p))
            qo.append(qo[-1] + n); full.append(full[-1] + n + p)
            cached.append(cached[-1] + p)
        q = torch.randn(qo[-1], 24, 256, device='cuda', dtype=torch.bfloat16)
        k, v = [torch.randn(qo[-1], 4, 256, device='cuda', dtype=torch.bfloat16) for _ in range(2)]
        if fp8:
            kc, vc = [(torch.randn(full[-1], 1, 4, 256, device='cuda') / scale).to(torch.float8_e4m3fn)
                      for scale in (.5, .25)]
            k_scale, v_scale = .5, .25
        else:
            kc, vc = [torch.randn(full[-1], 1, 4, 256, device='cuda', dtype=torch.bfloat16)
                      for _ in range(2)]
            k_scale = v_scale = None
        ptr = torch.tensor(qo, dtype=torch.int32, device='cuda')
        workspace = torch.empty(384 * 1024 * 1024, dtype=torch.uint8, device='cuda')
        fresh = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace, 'NHD', backend=fmha_backend)
        fresh.plan(ptr, ptr, 24, 4, 256, q_data_type=torch.bfloat16)
        if indices:
            paged = flashinfer.BatchPrefillWithPagedKVCacheWrapper(workspace, 'NHD', backend='fa2')
            paged.plan(ptr, torch.tensor(cached, device='cuda', dtype=torch.int32),
                       torch.tensor(indices, device='cuda', dtype=torch.int32),
                       torch.tensor([int(p > 0) for p in prefix], device='cuda', dtype=torch.int32),
                       24, 4, 256, 1, q_data_type=torch.bfloat16, kv_data_type=kc.dtype)
            a, sa = fresh.forward_return_lse(q, k, v, causal=True, sm_scale=256**-.5)
            b, sb = paged.forward_return_lse(q, (kc, vc), causal=False, sm_scale=256**-.5,
                                            k_scale=k_scale, v_scale=v_scale)
            output, _ = _safe_merge_state(a, sa, b, sb)
        else:
            output = fresh.forward(q, k, v, causal=True, sm_scale=256**-.5)
        directory = root / f'case{i}'; directory.mkdir()
        tensors = dict(q=q, k=k, v=v, key_cache=kc, value_cache=vc, output=output)
        save_file({n: t.cpu().contiguous() for n, t in tensors.items()}, str(directory/'model.safetensors'))
        (directory/'model.safetensors.index.json').write_text(json.dumps(
            dict(weight_map={n: 'model.safetensors' for n in tensors})))
        cases.append(dict(name=directory.name, extend=extend, prefix=prefix,
                          ragged_backend=fresh._backend, kv_dtype='e4m3' if fp8 else 'bf16'))
    (root/'cases.json').write_text(json.dumps(cases))


def main():
    venv = os.environ.get('QVAC_GRID_TEST_UPSTREAM_VENV')
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(str(Path(venv)/'bin/python'), [str(Path(venv)/'bin/python'), *sys.argv])
    if sys.argv[1] == '--reference':
        reference(Path(sys.argv[2]), sys.argv[3]); return
    parent = Path(os.environ.get('QVAC_GRID_TEST_OUTPUT_ROOT', os.environ.get('TMPDIR', os.getcwd())))
    root = Path(tempfile.mkdtemp(prefix='flashinfer-ragged-', dir=parent))
    with (root/'reference.log').open('w') as log:
        subprocess.run([sys.executable, __file__, '--reference', str(root), sys.argv[2]],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    subprocess.run([sys.argv[1], str(root), sys.argv[2]], check=True)


if __name__ == '__main__':
    main()
