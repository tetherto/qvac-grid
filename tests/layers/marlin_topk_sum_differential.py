"""Compare the shared Marlin consumer against source-verified target kernels."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    keys = ('QVAC_GRID_TEST_UPSTREAM_VENV', 'QVAC_GRID_TEST_UPSTREAM_SOURCE',
            'QVAC_GRID_TEST_DEEPSEEK_V41_PACKAGE', 'TMPDIR')
    if any(not os.environ.get(k) for k in keys):
        print('QVAC_GRID_TEST_SKIPPED: upstream venv/source/package/TMPDIR missing')
        return 77
    if Path(sys.prefix).resolve() != Path(os.environ[keys[0]]).resolve():
        return subprocess.call([str(Path(os.environ[keys[0]], 'bin/python')), __file__, *sys.argv[1:]])
    import torch
    import sglang
    from safetensors.torch import save_file
    from sglang.kernels.ops.moe.moe_topk_sum import moe_topk_sum
    if not torch.cuda.is_available():
        return 77
    relative = 'kernels/ops/moe/moe_topk_sum.py'
    actual = (Path(sglang.__file__).parent / relative).read_bytes()
    assert actual == (Path(os.environ[keys[1]]) / 'python/sglang' / relative).read_bytes()
    print(json.dumps(dict(source_sha256=hashlib.sha256(actual).hexdigest())), flush=True)
    torch.manual_seed(11021)
    tensors = {}
    for case, shape in enumerate(((1, 1, 128), (1, 8, 5120), (7, 8, 5120), (129, 10, 256))):
        for iteration in range(3):
            x = torch.randn(shape, device='cuda', dtype=torch.bfloat16)
            out = torch.empty((shape[0], shape[2]), device='cuda', dtype=x.dtype)
            # The reference fused_marlin_moe calls the default scale: routing
            # already scaled.
            moe_topk_sum(x, out)
            prefix = f'{case}.{iteration}.'
            tensors[prefix + 'x'] = x.cpu()
            tensors[prefix + 'expected'] = out.cpu()
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as directory:
        root = Path(directory)
        save_file(tensors, root / 'model.safetensors')
        (root / 'model.safetensors.index.json').write_text(json.dumps({
            'weight_map': {k: 'model.safetensors' for k in tensors}}))
        subprocess.run([sys.argv[1], directory, os.environ[keys[2]]], check=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
