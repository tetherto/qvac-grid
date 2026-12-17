"""Compare the actual native DeepSeek consumers with source-hashed SGLang kernels."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    required = ['QVAC_GRID_TEST_UPSTREAM_VENV', 'QVAC_GRID_TEST_UPSTREAM_SOURCE',
                'QVAC_GRID_TEST_ARTIFACTS', 'TMPDIR']
    if any(not os.environ.get(k) for k in required):
        print('QVAC_GRID_TEST_SKIPPED: upstream venv/source/artifacts/TMPDIR missing')
        return 77
    venv = Path(os.environ[required[0]])
    if Path(sys.prefix).resolve() != venv.resolve():
        return subprocess.run([str(venv/'bin/python'), __file__, *sys.argv[1:]]).returncode
    import torch
    import sglang
    from safetensors.torch import save_file
    from sglang.kernels.ops.embeddings.engram_gather import engram_gather
    from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import scatter_compact_to_strided_into
    from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
    from sglang.kernels.ops.sampling import argmax as sampling_argmax
    if not torch.cuda.is_available():
        return 77
    hashes = {}
    for module in ('embeddings/engram_gather.py', 'layernorm/mhc_head.py',
                   'speculative/dspark/dspark_verify_window.py', 'gemm/tiny_gemm.py',
                   'sampling/__init__.py', 'sampling/argmax_jit.py'):
        relative = Path('python/sglang/kernels/ops')/module
        expected = Path(os.environ[required[1]])/relative
        imported = Path(sglang.__file__).parent/'kernels/ops'/module
        digest = hashlib.sha256(expected.read_bytes()).hexdigest()
        assert hashlib.sha256(imported.read_bytes()).hexdigest() == digest, module
        hashes[str(relative)] = digest
    print(json.dumps(dict(source_sha256=hashes)), flush=True)
    torch.manual_seed(11011)
    cases, tensors = [], {}

    def save(name, **values):
        tensors.update({name+'.'+k: v.cpu().contiguous() for k, v in values.items()})

    for count in (1, 7, 33):
        for sort in (False, True):
            name = str(len(cases))
            cases.append(dict(name=name, kind='gather', sort=sort))
            w = (torch.arange(11*256, device='cuda').reshape(11, 256)%23-11).to(torch.float8_e4m3fn)
            s = (torch.arange(11*8, device='cuda').reshape(11, 8)%7+124).byte().view(torch.float8_e8m0fnu)
            save(name, w=w, s=s)
            for i in range(3):
                ids = (torch.arange(count, device='cuda')*7+i)%14-1
                out = torch.empty(count, 256, device='cuda', dtype=torch.bfloat16)
                engram_gather(w.data_ptr(), s.data_ptr(), ids, out, 256, 32, row_hi=11, sort_ids=sort)
                save(name+'.'+str(i), x=ids.reshape(1, -1), expected=out)
    for hc, hidden in ((2, 128), (4, 5120)):
        for rows in (1, 7):
            name = str(len(cases))
            cases.append(dict(name=name, kind='head'))
            w = torch.randn(hc, hc*hidden, device='cuda')*.01
            s = torch.tensor([.1], device='cuda')
            base = torch.randn(hc, device='cuda')*.01
            save(name, w=w, s=s, base=base)
            for i in range(3):
                x = torch.randn(rows, hc, hidden, device='cuda', dtype=torch.bfloat16)
                expected = fused_hc_head(x, w, s, base, norm_eps=1e-6, hc_eps=1e-6)
                save(name+'.'+str(i), x=x, expected=expected)
    for dtype, dim in ((torch.int64, 1), (torch.bfloat16, 17), (torch.bfloat16, 1025)):
        name = str(len(cases))
        cases.append(dict(name=name, kind='scatter', stride=5))
        save(name, w=torch.zeros(1), s=torch.zeros(1))
        for i, lengths in enumerate(([1, 3, 2], [2, 0, 4], [0, 5, 1])):
            lens = torch.tensor(lengths, device='cuda')
            x = torch.arange(sum(lengths)*dim, device='cuda').reshape(-1, dim).to(dtype)
            expected = torch.empty(15, dim, device='cuda', dtype=dtype)
            scatter_compact_to_strided_into(compact=x, verify_lens=lens, out=expected, stride=5, fill_value=-17)
            save(name+'.'+str(i), x=x, lens=lens, expected=expected)
    for n, k in ((256, 4096), (384, 5120), (128, 5120)):
        for rows in (1, 2, 8, 16):
            name = str(len(cases))
            cases.append(dict(name=name, kind='tiny'))
            w = torch.randn(n, k, device='cuda', dtype=torch.bfloat16)
            save(name, w=w, s=torch.zeros(1))
            for i in range(3):
                x = torch.randn(rows, k, device='cuda', dtype=torch.bfloat16)
                save(name+'.'+str(i), x=x, expected=tiny_gemm_bf16(x, w, out_dtype=torch.float32))
    # DSpark reaches the target sampling kernel without the removed model flag.
    for rows, cols, dtype in ((1, 4096, torch.float32), (65, 4096, torch.float32),
                              (7, 4097, torch.float32), (7, 4096, torch.bfloat16),
                              (7, 4096, torch.float16)):
        name = str(len(cases))
        cases.append(dict(name=name, kind='argmax'))
        save(name, w=torch.zeros(1), s=torch.zeros(1))
        for i in range(3):
            x = torch.randn(rows, cols, device='cuda', dtype=dtype)
            x[:, i] = x[:, -1] = 100
            save(name+'.'+str(i), x=x, expected=sampling_argmax(x))
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        root = Path(directory)
        save_file(tensors, str(root/'model.safetensors'))
        (root/'model.safetensors.index.json').write_text(json.dumps({'weight_map': {k: 'model.safetensors' for k in tensors}}))
        (root/'cases.json').write_text(json.dumps(cases))
        subprocess.run([sys.argv[1], directory, os.environ[required[2]]], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
