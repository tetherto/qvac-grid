"""Freeze the pinned Hopper DSA DeepGEMM logits inputs and valid outputs."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
import deep_gemm
from safetensors.torch import save_file
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == PIN
for rel in ["python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py"]:
    assert (source / rel).read_bytes() == subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:{rel}"])
assert importlib.metadata.version("sgl-deep-gemm") == "0.2.8"
assert torch.cuda.get_device_capability() == (9, 0)
torch.manual_seed(905312)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []

def save(prefix, name, t):
    tensors[prefix + name] = t.detach().cpu().contiguous().clone()

for heads in (32, 64):
    for compressed in (False, True):
        for keys in (1, 63, 64, 65, 255, 256, 257, 2049):
            rows = 5
            prefix = f"case{len(records)}."
            starts = torch.tensor([0, 0, keys // 4, keys // 2, keys], device="cuda", dtype=torch.int32)
            ends = torch.tensor([0, 1, keys // 2, keys, keys], device="cuda", dtype=torch.int32)
            # Compressed output stores keys relative to the start of each row.
            width = int((ends - starts).max().item()) if compressed else 0
            save(prefix, "meta", torch.tensor([0, width, heads]))
            save(prefix, "starts", starts); save(prefix, "ends", ends)
            for step in range(2):
                q = (torch.randn((rows, heads, 128), device="cuda") * 0.3).to(torch.float8_e4m3fn)
                k = (torch.randn((keys, 128), device="cuda") * 0.3).to(torch.float8_e4m3fn)
                scale = torch.rand((keys,), device="cuda") * 0.125 + 0.01
                weights = torch.randn((rows, heads), device="cuda") * 0.01
                logits = deep_gemm.fp8_mqa_logits(q, (k, scale), weights, starts, ends,
                                                clean_logits=False, max_seqlen_k=width)
                save(prefix, f"step{step}.layout", torch.tensor([*logits.shape, logits.stride(0)]))
                for name, t in dict(q=q, k=k, scale=scale, weights=weights, logits=logits).items():
                    save(prefix, f"step{step}.{name}", t)
            records.append(dict(kind="ragged", heads=heads, keys=keys, compressed=compressed))
            print(prefix, records[-1], flush=True)
    for lens in ([0, 1, 63, 64, 65], [255, 256, 257, 511, 512], [2047, 2048, 2049, 8195, 16385]):
        prefix = f"case{len(records)}."
        rows = len(lens)
        pages_per_row = (max(lens) + 63) // 64
        pages = rows * pages_per_row + 1
        table = torch.arange(1, pages, device="cuda", dtype=torch.int32).reshape(rows, -1).flip(1).contiguous()
        context = torch.tensor(lens, device="cuda", dtype=torch.int32).reshape(-1, 1)
        schedule = deep_gemm.get_paged_mqa_logits_metadata(context.clamp(min=1), 64, deep_gemm.get_num_sms())
        width = pages_per_row * 64
        save(prefix, "meta", torch.tensor([1, width, heads]))
        save(prefix, "context", context); save(prefix, "table", table); save(prefix, "schedule", schedule)
        for step in range(2):
            q = (torch.randn((rows, 1, heads, 128), device="cuda") * 0.3).to(torch.float8_e4m3fn)
            k = (torch.randn((pages, 64, 128), device="cuda") * 0.3).to(torch.float8_e4m3fn)
            scale = torch.rand((pages, 64), device="cuda") * 0.125 + 0.01
            cache = torch.cat([k.view(torch.uint8).reshape(pages, -1), scale.view(torch.uint8)], dim=1).contiguous()
            weights = torch.randn((rows, heads), device="cuda") * 0.01
            logits = deep_gemm.fp8_paged_mqa_logits(q, cache.view(pages, 64, 1, 132), weights,
                context, table, schedule, width, clean_logits=False)
            save(prefix, f"step{step}.layout", torch.tensor([*logits.shape, logits.stride(0)]))
            for name, t in dict(q=q, cache=cache, weights=weights, logits=logits).items():
                save(prefix, f"step{step}.{name}", t)
        records.append(dict(kind="paged", heads=heads, lengths=lens))
        print(prefix, records[-1], flush=True)

file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=PIN, deep_gemm=importlib.metadata.version("sgl-deep-gemm"),
    num_sms=deep_gemm.get_num_sms(), cases=records, sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} pinned Hopper MQA logits cases", flush=True)
