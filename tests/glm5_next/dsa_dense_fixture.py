"""Pinned SM90 DSA dense-prefill policy and MHA_ONE_SHOT FA3 outputs."""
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
from sglang.srt.model_executor.forward_batch_info import ForwardMode
# The FA3 binding the pin's DSA backend calls on CUDA (the sgl-fa3 wheel by default).
from sglang.srt.layers.attention import dsa_backend as pinned_dsa_backend
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == PIN


def pinned(rel):
    return subprocess.check_output(["git", "-C", str(source), "show", f"{PIN}:python/sglang/{rel}"])


assert Path(pinned_dsa_backend.__file__).resolve() == (source / "python/sglang/srt/layers/attention/dsa_backend.py").resolve()
for rel in ["srt/layers/attention/dsa_backend.py", "kernels/ops/attention/flash_attention.py",
            "kernels/ops/attention/flash_attention_v3.py"]:
    assert (source / "python/sglang" / rel).read_bytes() == pinned(rel), f"modified pinned source: {rel}"
backend = next(n for n in ast.parse(pinned("srt/layers/attention/dsa_backend.py")).body
               if isinstance(n, ast.ClassDef) and n.name == "DeepseekSparseAttnBackend")
scope = dict(torch=torch, flash_attn_varlen_func=pinned_dsa_backend.flash_attn_varlen_func,
             _is_cuda=True, _IS_GFX95=False, is_dsa_enable_prefill_cp=lambda: False)
nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
         *[n for n in backend.body if isinstance(n, ast.FunctionDef) and n.name in
           ("set_dsa_prefill_impl", "_forward_standard_mha")]]
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "pinned SM90 DSA dense", "exec"), scope)
assert torch.cuda.get_device_capability() == (9, 0)
torch.manual_seed(905315)
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []


def save(p, name, value):
    tensors[p + name] = value.detach().cpu().contiguous().clone()


cases = [
    ([1, 3, 4, 5, 255, 256, 257], None, 2048, 131072, True, False),
    ([3, 4, 5, 255, 256, 257, 2048], [1, 2, 3, 5, 7, 9, 17], 2048, 131072, True, False),
    ([2048], [17], 2048, 131072, True, False),
    ([2049], [17], 2048, 131072, True, False),
    ([1025, 1024], [1, 1], 2048, 2048, True, False),
    ([1024, 1024], [1, 1], 2048, 2048, True, False),
    ([257], [3], 2048, 131072, False, False),
    ([257], [3], 2048, 131072, True, True),
    ([257], [3], 256, 131072, True, False),
    ([257], [3], 0, 131072, True, False),
]
with torch.inference_mode():
    for dim, value_dim in ((128, 128), (192, 128), (128, 64)):
        for lens, qs, threshold, chunk, supported, graph in cases:
            qs = lens if qs is None else qs
            bs, heads = len(lens), 16  # TP4 local geometry
            capacity = (max(lens) + 255) // 256 * 256
            pages = bs * capacity // 256
            logical = torch.arange(1, pages + 1, device="cuda").flip(0).reshape(bs, -1)
            table = (logical[:, :, None] * 256 + torch.arange(256, device="cuda")).reshape(bs, -1).int()
            table = torch.cat((torch.zeros((1, capacity), device="cuda", dtype=torch.int32), table))
            rows = torch.arange(1, bs + 1, device="cuda").flip(0).long()
            seq = torch.tensor(lens, device="cuda", dtype=torch.int32)
            query_lens = torch.tensor(qs, device="cuda", dtype=torch.int32)
            batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, seq_lens_cpu=torch.tensor(lens),
                                    get_max_chunk_capacity=lambda: chunk)
            ref = SimpleNamespace(supports_mha_one_shot=supported, token_to_kv_pool=SimpleNamespace(dtype=torch.bfloat16),
                hisparse_coordinator=None, enable_auto_select_prefill_impl=False, device_sm_major=9,
                _is_in_breakable_cuda_graph=lambda: graph, _is_in_tc_piecewise_cuda_graph=lambda: False,
                _get_device_sm=lambda: 90, _is_blackwell=lambda: False)
            scope["envs"] = SimpleNamespace(SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=SimpleNamespace(get=lambda: threshold))
            scope["set_dsa_prefill_impl"](ref, batch)
            p = f"case{len(records)}."
            save(p, "meta", torch.tensor([bs, heads, dim, value_dim, capacity, threshold, chunk,
                                          supported, graph, ref.use_mha, False], dtype=torch.int64))
            for name, value in dict(lengths=seq, queries=query_lens, rows=rows, table=table).items(): save(p, name, value)
            if ref.use_mha:
                cu_q = torch.cat((torch.zeros(1, device="cuda", dtype=torch.int32), query_lens.cumsum(0, dtype=torch.int32)))
                cu_k = torch.cat((torch.zeros(1, device="cuda", dtype=torch.int32), seq.cumsum(0, dtype=torch.int32)))
                metadata = SimpleNamespace(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                                           max_seq_len_q=max(qs), max_seq_len_k=max(lens))
                layer = SimpleNamespace(tp_q_head_num=heads, tp_k_head_num=heads, tp_v_head_num=heads,
                                        head_dim=dim, v_head_dim=value_dim, scaling=dim ** -0.5)
                q = torch.randn((sum(qs), heads, dim), device="cuda", dtype=torch.bfloat16)
                packed = torch.randn((sum(lens), heads, dim + value_dim), device="cuda", dtype=torch.bfloat16)
                k, v = packed.split([dim, value_dim], dim=-1)
                try:
                    output = scope["_forward_standard_mha"](ref, q, k, v, layer, batch, metadata)
                except RuntimeError as error:
                    assert (dim, value_dim) == (128, 64) and "If V headdim is different" in str(error), str(error)
                    tensors[p + "meta"][-1] = True
                    output = None
                indices = torch.cat([table[rows[i], :n] for i, n in enumerate(lens)]).long()
                for name, value in dict(q=q, kv=packed, indices=indices, cu_q=cu_q, cu_k=cu_k).items(): save(p, name, value)
                if output is not None: save(p, "output", output)
            records.append(dict(lengths=lens, queries=qs, head_dim=dim, value_dim=value_dim, use_mha=bool(ref.use_mha),
                                rejected=bool(tensors[p + "meta"][-1])))
file = out / "fixture.safetensors"; save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=PIN, cases=records,
    backend_sha256=hashlib.sha256(pinned("srt/layers/attention/dsa_backend.py")).hexdigest(),
    sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} pinned dense-policy cases, {sum(r['use_mha'] for r in records)} MHA forwards", flush=True)
