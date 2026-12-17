"""Record pinned NoPE TRT-LLM Q/K casts, cache writes and sparse forwards."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import sglang
    from sglang.srt.layers.attention import dsa_backend, trtllm_mla_backend
    from sglang.kernels.ops.attention.dsa import transform_index
    from sglang.kernels.ops.attention import utils
    from sglang.kernels.ops.kvcache import mla_buffer
    from sglang.srt.mem_cache import memory_pool
    from sglang.srt.mem_cache.memory_pool import unwrap_write_loc
    root = Path(sglang.__file__).resolve().parents[2]
    sources = {}
    for module in (dsa_backend, trtllm_mla_backend, transform_index, utils, mla_buffer, memory_pool):
        path = Path(inspect.getfile(module))
        relative = str(path.relative_to(root))
        expected = subprocess.check_output(["git", "-C", str(root), "show", f"{PIN}:{relative}"])
        assert path.read_bytes() == expected, path
        sources[relative] = hashlib.sha256(expected).hexdigest()
    torch.manual_seed(99)
    tensors, records = {}, []
    workspace_bytes = 384 * 1024 * 1024
    workspace = torch.empty(workspace_bytes, device="cuda", dtype=torch.uint8)
    capacity, context, page, dim = 16384, 4096, 256, 512
    table = torch.zeros(4, context, device="cuda", dtype=torch.int32)
    for row in range(1, 4):
        table[row] = torch.arange(context, device="cuda") + page + (row - 1) * 4352
    with torch.inference_mode():
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for heads in (16, 32):
                for extend in (False, True):
                    lens = [4095, 257, 17] if extend else [4095, 257, 1]
                    req = [3, 1, 2] if extend else [3, 1, 0]
                    qlens = [1, 15, 17] if extend else [1, 1, 1]
                    expanded, locations, selected = [], [], []
                    topk = 2048
                    for length, row, qlen in zip(lens, req, qlens):
                        for position in range(length - qlen, length):
                            n = position + 1
                            expanded.append(n)
                            locations.append(table[row, position])
                            ids = torch.full((topk + 3,), -1, device="cuda", dtype=torch.int32)
                            full = n // 4 * 4
                            take = min(full, topk)
                            ids[:take] = table[row, :take]
                            ids[take:take + n % 4] = table[row, full:n]
                            if row == 0:
                                ids.fill_(-1)
                            selected.append(ids)
                    rows = len(expanded)
                    loc = torch.stack(locations).long()
                    lengths = torch.tensor([min(n // 4 * 4, topk) + n % 4 for n in expanded],
                                           device="cuda", dtype=torch.int32)
                    backend = SimpleNamespace(kv_cache_dtype=dtype, qk_rope_head_dim=0,
                        kv_lora_rank=dim, kv_cache_dim=dim, physical_page_size=64,
                        qk_nope_head_dim=128, attn_dcp_size=1, attn_dcp_rank=0,
                        dsa_shards_index_k=False, use_fused_topk=True,
                        dsa_topk_backend=SimpleNamespace(is_sgl_kernel=lambda: True),
                        workspace_buffer=workspace, num_dcp_q_heads=heads, device="cuda:0")
                    for name in ("_forward_trtllm", "_pad_topk_indices", "_get_fused_topk_page_table",
                                 "_pad_trtllm_sparse_page_table", "_multi_ctas_kv_counter_for"):
                        setattr(backend, name, MethodType(getattr(dsa_backend.DeepseekSparseAttnBackend, name), backend))
                    backend._multi_ctas_kv_counter_buffer = trtllm_mla_backend.make_persistent_multi_ctas_kv_counter_buffer(
                        torch.device("cuda:0"), heads, max_batch_size=rows)
                    backend.forward_metadata = SimpleNamespace(cache_seqlens_int32=lengths,
                        max_seq_len_k=max(lens))
                    layer = SimpleNamespace(tp_q_head_num=heads, head_dim=dim, v_head_dim=dim,
                        layer_id=7, scaling=128**-.5, is_cross_attention=False)
                    record = dict(meta=torch.tensor([capacity, context, page, heads, topk, workspace_bytes, int(extend)]),
                        seq_lens=torch.tensor(lens), req_rows=torch.tensor(req), qlens=torch.tensor(qlens),
                        table=table, locations=loc, lengths=lengths,
                        expanded=torch.tensor(expanded, device="cuda", dtype=torch.int32))
                    for repeat in (0, 1):
                        suffix = "2" if repeat else ""
                        query = torch.randn(rows, heads, dim, device="cuda", dtype=torch.bfloat16) * .25
                        key = torch.randn(rows, 1, dim, device="cuda", dtype=torch.bfloat16) * .25
                        cache = (torch.randn(capacity + page, 1, dim, device="cuda", dtype=torch.bfloat16) * .25).to(dtype)
                        cache[0].zero_()
                        initial = cache.clone()
                        indices = torch.stack(selected)
                        if repeat:
                            for ids in indices:
                                valid = int((ids >= 0).sum().item())
                                ids[:valid] = ids[:valid].flip(0)
                        def store(_layer, at, k, _rope):
                            # The pool's write door unwraps the backend's KVWriteLoc.
                            mla_buffer.set_mla_kv_buffer_triton(cache, unwrap_write_loc(at)[0], k, None)
                        backend.kv_layers = SimpleNamespace(layer=lambda _: SimpleNamespace(store_mla=store),
                            read=lambda _: SimpleNamespace(key=lambda: cache))
                        empty_q = torch.empty(rows, heads, 0, device="cuda", dtype=torch.bfloat16)
                        empty_k = torch.empty(rows, 1, 0, device="cuda", dtype=torch.bfloat16)
                        output = backend._forward_trtllm(query, key, key, layer,
                            SimpleNamespace(out_cache_loc=loc, out_cache_loc_is_physical=False),
                            lengths, q_rope=empty_q,
                            k_rope=empty_k, topk_indices=indices, is_prefill=extend)
                        assert torch.isfinite(output).all()
                        for name, value in dict(query=query, key=key, cache=initial, topk=indices,
                                                output=output.reshape(rows, heads, dim), cache_out=cache).items():
                            record[name + suffix] = value
                    prefix = f"case{len(records)}."
                    for name, value in record.items():
                        tensors[prefix + name] = value.cpu().contiguous().clone()
                    records.append(dict(dtype=str(dtype), heads=heads, extend=extend, rows=rows))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "model.safetensors"
    save_file(tensors, str(path))
    (args.output / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: path.name for k in tensors}}))
    (args.output / "source.json").write_text(json.dumps(dict(pin=PIN, sources=sources, cases=records,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))
    print(f"PASS recorded {len(records)} pinned DSA TRT-LLM cache/backend cases", flush=True)


if __name__ == "__main__":
    main()
