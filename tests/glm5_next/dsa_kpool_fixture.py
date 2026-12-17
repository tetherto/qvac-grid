"""Record unmodified pinned pooled compression and device-plan kernels."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from sglang.srt.layers.attention.dsa import kpool_plan as kp
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.runtime_context import get_parallel
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    kpool_assemble_softmax_rotate_write_cache, scatter_kpool_tail_updates,
    kpool_decode_update_and_maybe_write_cache,
)
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

pin = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == pin
for relative in ["python/sglang/srt/layers/attention/dsa/kpool_plan.py",
                 "python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py"]:
    assert (source / relative).read_bytes() == subprocess.check_output(
        ["git", "-C", str(source), "show", f"{pin}:{relative}"])
torch.manual_seed(905310)
get_parallel().override_permanently(attn_cp_size=1)  # TP4, no context parallelism
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []
for factor in [2, 4, 8, 16]:
    for extra in [0, 5]:
        for rounded in [False, True]:
            # Empty pooled history, unfinished prefix, page, and long top-k
            # positions in one ragged batch; reverse allocator page ordering.
            lengths = [1, factor, 257, 2049, 8195]
            queries = [1, 1, 19, 33, 65]
            rows = [5, 2, 4, 1, 3]
            page = factor * 64
            pages_per_req = (max(lengths) + page - 1) // page
            num_pages = 5 * pages_per_req + 1
            size = (num_pages - 1) * page
            logical = torch.arange(1, num_pages, device="cuda").flip(0).view(5, -1)
            physical = (logical[:, :, None] * factor + torch.arange(factor, device="cuda")).reshape(5, -1).to(torch.int32)
            expanded = torch.cat([torch.arange(n-q+1, n+1, device="cuda", dtype=torch.int32)
                                  for n, q in zip(lengths, queries)])
            batch = SimpleNamespace(batch_size=5, seq_lens_cpu=torch.tensor(lengths),
                extend_seq_lens_cpu=queries, req_pool_indices_cpu=torch.tensor(rows),
                seq_lens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                attn_cp_metadata=None)
            cpu = kp._kpool_cpu_plan(batch, factor, 64)
            plan = kp._kpool_plan_to_gpu(cpu, batch, physical, physical, expanded,
                torch.tensor(rows, device="cuda"), factor, 64, TopkTransformMethod.RAGGED)
            pool = SimpleNamespace(index_kpool=factor, page_size=page, index_page_size=64,
                                   index_head_dim=128, tail_extra_slots=extra)
            buf = torch.zeros((num_pages, 64 * 132), device="cuda", dtype=torch.uint8)
            tail_k = torch.randn((6, factor + extra, 128), device="cuda", dtype=torch.bfloat16)
            tail_score = torch.randn_like(tail_k)
            key = torch.randn((sum(queries), 128), device="cuda", dtype=torch.bfloat16)
            score = torch.randn_like(key)
            ape = torch.randn((factor, 128), device="cuda", dtype=torch.float32)
            prefix = f"case{len(records)}."
            def save(name, t):
                tensors[prefix + name] = t.detach().cpu().contiguous().clone()
            save("meta", torch.tensor([size, page, factor, extra, int(rounded)], dtype=torch.int64))
            for name, value in dict(lengths=torch.tensor(lengths), queries=torch.tensor(queries, dtype=torch.int32),
                                    rows=torch.tensor(rows), physical=physical, expanded=expanded,
                                    key=key, score=score, ape=ape, tail_k=tail_k, tail_score=tail_score).items():
                save(name, value)
            for name in ["req", "pool_id", "n_from_tail", "chunk_src", "tail_logical_base", "write_loc"]:
                save("plan." + name, getattr(plan.writes, name))
            for native, ref in [("tail_req", "req"), ("tail_dst_logical_start", "dst_logical_start"),
                                ("tail_chunk_src", "chunk_src"), ("tail_n_write", "n_write")]:
                save("plan." + native, getattr(plan.tails, ref))
            for name in ["pooled_seq_lens_expanded", "ragged_concat_page_table", "ragged_q_ks", "ragged_q_ke"]:
                save("plan." + name, getattr(plan, name))
            kpool_assemble_softmax_rotate_write_cache(pool, buf, key, score, tail_k, tail_score,
                plan.writes.req, plan.writes.n_from_tail, plan.writes.chunk_src,
                plan.writes.tail_logical_base, ape, plan.writes.write_loc, round_scale=rounded)
            scatter_kpool_tail_updates(pool, key, score, tail_k, tail_score,
                plan.tails.req, plan.tails.dst_logical_start, plan.tails.chunk_src, plan.tails.n_write)
            save("extend.index", buf); save("extend.tail_k", tail_k); save("extend.tail_score", tail_score)
            # Consecutive decode closes groups, wraps tail rings and crosses
            # page boundaries. Padding/invalid rows must leave state untouched.
            seq = batch.seq_lens.clone()
            req = torch.tensor(rows, device="cuda", dtype=torch.int64)
            for step in range(factor + 2):
                pos = seq.to(torch.int64).clone()
                seq += 1
                loc = torch.ones(5, device="cuda", dtype=torch.int64)
                if step == factor:
                    loc[0] = 0; pos[1] = -1; pos[2] = seq[2]
                dk = torch.randn((5, 128), device="cuda", dtype=torch.bfloat16)
                ds = torch.randn_like(dk)
                for name, value in dict(key=dk, score=ds, pos=pos, seq=seq, loc=loc).items():
                    save(f"decode{step}." + name, value)
                kpool_decode_update_and_maybe_write_cache(pool, buf, tail_k, tail_score,
                    dk, ds, ape, physical, req, pos, seq, loc, round_scale=rounded)
                for name, value in dict(index=buf, tail_k=tail_k, tail_score=tail_score).items():
                    save(f"decode{step}." + name, value)
            records.append(dict(factor=factor, tail_extra=extra, rounded=rounded, decode_steps=factor+2))
file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=pin, cases=records,
    sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} pinned device-plan/extend/decode compression cases", flush=True)
