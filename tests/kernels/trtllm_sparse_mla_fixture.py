#!/usr/bin/env python3
"""Record SGLang's DSA NoPE TRT-LLM forward, with live padding/route changes."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
from types import MethodType, SimpleNamespace

import torch
from safetensors.torch import save_file
import sys
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    import sglang
    from sglang.srt.layers.attention import dsa_backend, trtllm_mla_backend
    from sglang.kernels.ops.attention.dsa import transform_index

    root = Path(sglang.__file__).resolve().parents[2]
    sources = {}
    for module in (dsa_backend, trtllm_mla_backend, transform_index):
        path = Path(inspect.getfile(module))
        rel = str(path.relative_to(root))
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{rel}"])
        assert path.read_bytes() == expected, f"modified pinned source: {path}"
        sources[rel] = hashlib.sha256(expected).hexdigest()
    torch.manual_seed(94)
    tensors, cases = {}, 0
    workspace_bytes = 384 * 1024 * 1024  # the reference default
    workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
    # TP4/TP2 head widths and a smaller geometry; pooled DSA uses physical
    # pages of 64. Include non-aligned top-k widths and graph padding rows.
    for dtype in (torch.bfloat16, torch.float8_e4m3fn):
        for heads, rows, width in ((16, 1, 2051), (32, 8, 2051), (8, 33, 7)):
            # Bind unchanged reference methods to explicit fixture storage,
            # avoiding unrelated runtime-context pool ownership properties.
            backend = SimpleNamespace()
            for name in ("_forward_trtllm", "_pad_topk_indices", "_get_fused_topk_page_table",
                         "_pad_trtllm_sparse_page_table", "_multi_ctas_kv_counter_for"):
                setattr(backend, name, MethodType(getattr(dsa_backend.DeepseekSparseAttnBackend, name), backend))
            backend.kv_cache_dtype = dtype
            backend.qk_rope_head_dim = 0
            backend.qk_nope_head_dim = 128
            backend.kv_lora_rank = backend.kv_cache_dim = 512
            backend.physical_page_size = 64
            backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
            backend.dsa_shards_index_k = False
            backend.use_fused_topk = True
            backend.dsa_topk_backend = SimpleNamespace(is_sgl_kernel=lambda: True)
            backend.workspace_buffer = workspace
            backend._multi_ctas_kv_counter_buffer = trtllm_mla_backend.make_persistent_multi_ctas_kv_counter_buffer(
                torch.device("cuda:0"), heads, max_batch_size=rows)
            backend.num_dcp_q_heads = heads
            backend.device = "cuda:0"
            layer = SimpleNamespace(tp_q_head_num=heads, head_dim=512, v_head_dim=512,
                                    layer_id=0, scaling=512**-.5)
            record = {"meta": torch.tensor([heads, rows, width, 4096, workspace_bytes])}
            for repeat in (0, 1):
                suffix = "2" if repeat else ""
                q = (torch.randn(rows, heads, 512, device="cuda", dtype=torch.bfloat16)*.25).to(dtype)
                cache = (torch.randn(64, 1, 64, 512, device="cuda", dtype=torch.bfloat16)*.25).to(dtype)
                indices = torch.randint(4096, (rows, width), device="cuda", dtype=torch.int32)
                active = torch.arange(rows, device="cuda", dtype=torch.int32) * 13 + (33 if repeat else 7)
                active = active.clamp_max(width)
                active[0] = width // 2 if repeat else width
                if rows > 1:
                    active[-1] = 0
                indices.masked_fill_(torch.arange(width, device="cuda")[None, :] >= active[:, None], -1)
                # Reference decode graph metadata fills padding sequences with
                # length one; the sparse metadata helper supplies dummy KV 0.
                lengths = active.clamp_min(1)
                backend.forward_metadata = SimpleNamespace(cache_seqlens_int32=lengths, max_seq_len_k=4096)
                backend.kv_layers = SimpleNamespace(read=lambda _: SimpleNamespace(key=lambda: cache))
                empty_rope = torch.empty(rows, 1, 0, device="cuda", dtype=dtype)
                out = backend._forward_trtllm(q, cache.view(-1, 512)[:rows], None, layer,
                    SimpleNamespace(), None, save_kv_cache=False, q_rope=None,
                    k_rope=empty_rope, topk_indices=indices, is_prefill=rows == 33)
                assert torch.isfinite(out).all(), (str(dtype), heads, rows, width, repeat,
                    (~torch.isfinite(out)).reshape(rows, -1).sum(1).cpu().tolist())
                for name, tensor in dict(query=q, cache=cache, topk=indices, lengths=lengths,
                                         output=out.reshape(rows, heads, 512)).items():
                    record[name+suffix] = tensor.cpu().contiguous()
            for name, tensor in record.items():
                tensors[f"case{cases}." + name] = tensor
            cases += 1
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.safetensors"
    save_file(tensors, str(path))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {name: path.name for name in tensors}}))
    (args.output / "source.json").write_text(json.dumps(dict(upstream=PIN,
        gpu=torch.cuda.get_device_name(), sources=sources, cases=cases,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))


if __name__ == "__main__":
    main()
