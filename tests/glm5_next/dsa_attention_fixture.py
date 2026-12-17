"""Pinned pooled-tail FA3 NoPE MLA, isolated from indexer/MoE selection."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
# The FA3 binding the pin's DSA backend calls on CUDA (the sgl-fa3 wheel by default).
from sglang.srt.layers.attention import dsa_backend as pinned_dsa_backend
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

distributed = "--tp4" in sys.argv[2:]
rank, world = 0, 1
if distributed:
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 4, "TP4 fixture requires four processes/devices"
    torch.cuda.set_device(rank)
    torch.distributed.init_process_group("nccl")

pin = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin


def tree(path):
    return ast.parse(subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:python/sglang/{path}"]))


assert Path(pinned_dsa_backend.__file__).resolve() == (source / "python/sglang/srt/layers/attention/dsa_backend.py").resolve()
for rel in ["srt/layers/attention/dsa_backend.py", "kernels/ops/attention/flash_attention.py",
            "kernels/ops/attention/flash_attention_v3.py"]:
    assert (source / "python/sglang" / rel).read_bytes() == subprocess.check_output(
        ["git", "-C", str(source), "show", f"{pin}:python/sglang/{rel}"]), f"modified pinned source: {rel}"
backend = next(n for n in tree("srt/layers/attention/dsa_backend.py").body if isinstance(n, ast.ClassDef) and n.name == "DeepseekSparseAttnBackend")
method = next(n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_fa3")
compute = next(n for n in tree("srt/layers/attention/dsa/utils.py").body if isinstance(n, ast.FunctionDef) and n.name == "compute_dsa_seqlens")
scope = dict(torch=torch, flash_attn_with_kvcache=pinned_dsa_backend.flash_attn_with_kvcache)
nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method, compute]
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "pinned DSA FA3", "exec"), scope)
torch.manual_seed(9053)
out = Path(sys.argv[1])
if distributed:
    out = out / f"rank{rank}"
out.mkdir(parents=True, exist_ok=True)
records, tensors = [], {}
factor, logical_page, topk, dim, heads = 4, 256, 2048, 512, 16  # fixture geometry, TP4
ref = SimpleNamespace(dsa_index_kpool=factor, num_splits=0)
for length in [1, 3, 4, 5, 255, 256, 257, 2047, 2048, 2049, 8195]:
    for queries in sorted({1, min(3, length)}):
        capacity = ((length + logical_page - 1) // logical_page) * logical_page
        cache = torch.randn(capacity + logical_page, 1, dim, device="cuda", dtype=torch.bfloat16)
        # All ranks draw the same global input, then take disjoint head shards.
        # KV and selected physical token ids remain replicated, as with TP-only DSA.
        q = torch.randn(queries, heads * world, dim, device="cuda", dtype=torch.bfloat16)
        q = q[:, rank * heads:(rank + 1) * heads].contiguous()
        prefix = f"case{len(records)}."
        tensors[prefix + "meta"] = torch.tensor([length, queries, topk, heads, capacity, dim], dtype=torch.int64)
        tensors[prefix + "cache"] = cache.cpu()
        for suffix, end, query in [("", length, q), ("2", max(queries, length - 1), q * 0.5)]:
            lengths = torch.arange(end - queries + 1, end + 1, dtype=torch.int32, device="cuda")
            table = torch.full((queries, topk + factor - 1), -1, device="cuda", dtype=torch.int32)
            for row, n in enumerate(lengths.tolist()):
                pools = torch.randperm(n // factor, device="cuda")[:topk // factor]
                history = (pools[:, None] * factor + torch.arange(factor, device="cuda")).flatten()
                tail = torch.arange(n // factor * factor, n, device="cuda")
                chosen = torch.cat([history, tail]).int() + logical_page
                table[row, :chosen.numel()] = chosen
            selected = scope["compute_dsa_seqlens"](lengths, topk, factor)
            cu_q = torch.arange(queries + 1, dtype=torch.int32, device="cuda")
            cu_k = torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), selected.cumsum(0, dtype=torch.int32)])
            expected = scope["_forward_fa3"](ref, query[..., :0], cache, dim, query, table, selected,
                                              cu_q, cu_k, 1, dim ** -0.5, 0.0, 1)
            tensors[prefix + "q" + suffix] = query.cpu().contiguous()
            tensors[prefix + "topk" + suffix] = table.cpu()
            tensors[prefix + "output" + suffix] = expected.cpu()
            if distributed:
                gathered = [torch.empty_like(expected) for _ in range(world)]
                torch.distributed.all_gather(gathered, expected.contiguous())
                tensors[prefix + "gathered_output" + suffix] = torch.cat(gathered).cpu()
        records.append(dict(length=length, queries=queries, topk=topk, local_heads=heads))
file = out / "fixture.safetensors"; save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=pin, cases=records, rank=rank, world_size=world,
    sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} pinned TP4-local-head pooled FA3 extend/decode fixtures")
if distributed:
    torch.distributed.destroy_process_group()
