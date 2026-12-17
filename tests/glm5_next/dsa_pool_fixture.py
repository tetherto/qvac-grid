"""Record pinned NoPE MLA / FP8 index writes on a claimed CUDA device."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
import sglang
from safetensors.torch import save_file
from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_triton
from sglang.kernels.ops.kvcache.dsa_index_k_cache import SetKAndS
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(sglang.__file__).resolve().parents[2]
relatives = ["python/sglang/kernels/ops/kvcache/mla_buffer.py",
             "python/sglang/kernels/ops/kvcache/dsa_index_k_cache.py"]
assert source == Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"]).resolve(), "fixture must import the pinned checkout"
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
for relative in relatives:
    assert (source / relative).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:{relative}"])
torch.manual_seed(9053)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []
for kpool in [1, 4, 8]:
    for n, dim in [(1, 512), (7, 128), (65, 512), (129, 513)]:
        logical_page = 64 * kpool
        capacity = max(2 * logical_page, (n // logical_page + 1) * logical_page)
        pages = (capacity + logical_page + 1) // logical_page
        buf = torch.zeros((capacity + logical_page, 1, dim), device="cuda", dtype=torch.bfloat16)
        index = torch.zeros((pages, 64 * 132), device="cuda", dtype=torch.uint8)
        # One padding location, then distinct rows across page boundaries.
        loc = torch.randperm(buf.size(0) - 1, device="cuda")[:n-1] + 1
        loc = torch.cat([torch.zeros(1, device="cuda", dtype=torch.int64), loc])
        idx_loc = torch.randperm(pages * 64, device="cuda")[:n]
        key = torch.randn(n, 1, dim, device="cuda", dtype=torch.bfloat16)
        index_key = torch.randn(n, 128, device="cuda").to(torch.float8_e4m3fn)
        scale = torch.rand(n, 1, device="cuda", dtype=torch.float32)
        pool = SimpleNamespace(index_page_size=64, index_head_dim=128, quant_block_size=128)
        prefix = f"case{len(records)}."
        tensors[prefix + "meta"] = torch.tensor([capacity, logical_page, dim, kpool], dtype=torch.int64)
        for name, tensor in dict(loc=loc, index_loc=idx_loc, key=key, index_key=index_key, scale=scale).items():
            tensors[prefix + name] = tensor.cpu().contiguous()
        set_mla_kv_buffer_triton(buf, loc, key, None)
        SetKAndS.execute(pool=pool, buf=index, loc=idx_loc, index_k=index_key, index_k_scale=scale)
        tensors[prefix + "expected_kv"] = buf.cpu()
        tensors[prefix + "expected_index"] = index.cpu()
        records.append(dict(n=n, dim=dim, kpool=kpool))
file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=pin, cases=records,
    sources={relative: hashlib.sha256((source / relative).read_bytes()).hexdigest() for relative in relatives},
    sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} pinned NoPE/index-write cases")
