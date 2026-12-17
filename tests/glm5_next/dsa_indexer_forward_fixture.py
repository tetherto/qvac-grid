"""Freeze SGLang's complete single-stream NoPE pooled-indexer forward.

The test context publishes original IndexerKPool methods, replicated linears,
LayerNorm, KPool plans and compression kernels. Storage is a unit-test pool
facade; distributed execution and the decoder are outside this fixture.
Run in independent processes with identical seeds; retain every recording.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import deep_gemm
import torch
from safetensors.torch import save_file
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import DSAPagedMQALogitsBackend
from sglang.srt.layers.attention.dsa import kpool_plan as kp
from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
    build_pooled_page_table_64, build_kpool_topk_v2_plan,
    kpool_decode_update_and_maybe_write_cache,
)
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_parallel
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
source = Path(os.environ["QVAC_GRID_TEST_UPSTREAM_SOURCE"])
# Accept source exports without Git metadata, but bind every fixture dependency
# listed here to its expected hash rather than trusting the export directory
# name.
expected_sources = {
    "python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py":
        "5307720b3268c96962abdcd66bfd060698f01551b70b5342df87f00fe1631fd5",
    "python/sglang/srt/layers/attention/dsa/dsa_indexer_metadata.py":
        "f2b173640e4d1a6a6d461f76108139e50c9d705fa2c1b6cf0430e0cfdd6b01a8",
    "python/sglang/srt/layers/attention/dsa/dsa_topk_backend.py":
        "998daa7021f3f88b19baf15f066cdde75dcccc6fd041848616f634c3c99caa94",
    "python/sglang/srt/layers/attention/dsa/kpool_plan.py":
        "ce0bf75ae68612f7cd79ff626ea49f1e951fa4662a2d5ec99c0f8d3b8f0b5a5d",
    "python/sglang/srt/layers/attention/dsa/kpool_fp8_index.py":
        "87e50fb7d470c42669bf7e218ac5b9b70055d204d077fe34ab6430ef8a12ddaa",
}
sources = list(expected_sources)
for rel, expected in expected_sources.items():
    assert hashlib.sha256((source / rel).read_bytes()).hexdigest() == expected
assert importlib.metadata.version("sgl-deep-gemm") == "0.2.8"
assert torch.cuda.get_device_capability() == (9, 0)
get_parallel().override_permanently(attn_cp_size=1, attn_dcp_size=1)
torch.manual_seed(905314)
torch.set_default_dtype(torch.bfloat16)
torch.backends.cuda.matmul.allow_tf32 = False
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
tensors, records = {}, []


def save(prefix, name, value):
    tensors[prefix + name] = value.detach().cpu().contiguous().clone()


with torch.inference_mode():
    for heads in (32, 64):
        for factor in (4, 8):
            for mode, batch_size in ((("short_prefix", 5), ("short_full", 5), ("transition", 5))
                                     if os.environ.get("QVAC_GRID_TEST_DSA_INDEXER_FORWARD_SCOPE") == "short"
                                     else (("decode", 5), ("decode", 33), ("extend", 5))):
                prefix = f"case{len(records)}."
                rounded = factor == 8
                hidden, rank, dim, topk = 256, 192, 128, 2048
                obj = IndexerKPool.__new__(IndexerKPool)
                torch.nn.Module.__init__(obj)
                obj.n_heads, obj.head_dim, obj.rope_head_dim = heads, dim, 0
                obj.skip_rope, obj.softmax_scale = True, dim ** -0.5
                obj.index_kpool, obj.index_topk = factor, topk
                obj.index_kpool_compress, obj.index_kpool_always_select_tail = True, True
                obj.alt_stream = obj.compress_gate_stream = None
                obj.block_size, obj.scale_fmt = 128, "ue8m0" if rounded else None
                obj.sm_count = deep_gemm.get_num_sms()
                obj.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve("auto")
                obj.wq_b = ReplicatedLinear(rank, heads * dim, bias=False, params_dtype=torch.bfloat16).cuda()
                obj.wk = ReplicatedLinear(hidden, dim, bias=False, params_dtype=torch.bfloat16).cuda()
                obj.weights_proj = ReplicatedLinear(hidden, heads, bias=False, params_dtype=torch.float32).cuda()
                obj.k_norm = LayerNorm(dim, dtype=torch.float32).cuda()
                obj.index_kpool_compress_gate = torch.nn.Parameter(torch.randn((dim, hidden), device="cuda") * 0.01)
                obj.index_kpool_compress_ape = torch.nn.Parameter(torch.randn((factor, dim), device="cuda", dtype=torch.float32) * 0.01)
                for name, param in obj.named_parameters():
                    if "compress" not in name:
                        param.copy_(torch.randn_like(param) * (0.1 if name.endswith("weight") else 0.01))
                    save(prefix, "weight." + name, param)

                base_lens = {"short_prefix": [1, 255, 256, 257, 2048],
                             "short_full": [1, 3, 4, 5, 257],
                             "transition": [1, 257, 2047, 2048, 2048]}.get(mode, [1, 257, 2048, 2049, 8195])
                lengths = (base_lens * ((batch_size + 4) // 5))[:batch_size]
                if batch_size == 33:
                    lengths[-1] = 8195
                page_size = 64 * factor
                pages_per_req = (max(lengths) + (mode == "transition") + page_size - 1) // page_size
                capacity = pages_per_req * page_size
                pages = batch_size * pages_per_req + 1
                # Request rows and logical pages deliberately have different
                # orders. Every logical page has factor physical index pages.
                logical = torch.arange(1, pages, device="cuda").flip(0).reshape(batch_size, -1)
                table = (logical[:, :, None] * page_size + torch.arange(page_size, device="cuda")).reshape(batch_size, -1).int()
                req_table = torch.cat((torch.zeros((1, capacity), device="cuda", dtype=torch.int32), table))
                requests = SimpleNamespace(req_to_token=req_table)
                cache = torch.empty((pages, 64 * 132), device="cuda", dtype=torch.uint8)
                tail_k = torch.empty((batch_size + 1, factor + 5, dim), device="cuda")
                tail_score = torch.empty_like(tail_k)
                pool = SimpleNamespace(index_kpool=factor, index_kpool_compress=True, index_page_size=64,
                    page_size=page_size, index_head_dim=dim, tail_extra_slots=5,
                    get_index_k_with_scale_buffer=lambda layer_id: cache,
                    get_compress_tail_buffers=lambda layer_id: (tail_k, tail_score))

                def decode_write(**kwargs):
                    kwargs.pop("layer_id")
                    kpool_decode_update_and_maybe_write_cache(pool, cache, tail_k, tail_score, **kwargs)

                pool.kpool_decode_update_index_cache = decode_write
                backend = SimpleNamespace(token_to_kv_pool=pool, req_to_token_pool=requests)
                save(prefix, "meta", torch.tensor([mode == "decode", heads, hidden, rank, factor, rounded,
                     topk, batch_size, capacity, (pages - 1) * page_size], dtype=torch.int64))
                save(prefix, "req_table", req_table)
                with forward_context(ForwardContext(attn_backend=backend)):
                    for step in range(2):
                        sp = prefix + f"step{step}."
                        lens = [max(1, n - step) for n in lengths]
                        if mode == "transition" and step:
                            lens[-1] = 2049
                        qs = [1] * batch_size if mode == "decode" else [1, 19, 33, 5, 65]
                        if mode == "short_prefix": qs = [1, 7, 8, 9, 17]
                        if mode == "short_full": qs = lens
                        rows = list(range(1, batch_size + 1))
                        if step:
                            rows.reverse()
                        req = torch.tensor(rows, device="cuda", dtype=torch.int64)
                        seq = torch.tensor(lens, device="cuda", dtype=torch.int32)
                        expanded = torch.cat([torch.arange(n - q + 1, n + 1, device="cuda", dtype=torch.int32)
                                              for n, q in zip(lens, qs)])
                        pos = expanded.long() - 1
                        query_to_batch = torch.repeat_interleave(torch.arange(batch_size, device="cuda", dtype=torch.int32),
                            torch.tensor(qs, device="cuda"), output_size=sum(qs))
                        req_per_q = req[query_to_batch.long()]
                        locations = req_table[req_per_q, pos].long()
                        physical = (req_table[req, :(capacity if mode == "decode" else max(lens)):64] // 64).contiguous()
                        pooled = build_pooled_page_table_64(physical, factor).contiguous()
                        pooled_lens = expanded // factor
                        schedule = deep_gemm.get_paged_mqa_logits_metadata(pooled_lens.view(-1, 1).clamp(min=1), 64, obj.sm_count) if mode == "decode" else None
                        plan = build_kpool_topk_v2_plan(pooled_lens) if mode == "decode" else None
                        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE if mode == "decode" else ForwardMode.EXTEND,
                            batch_size=batch_size, seq_lens_cpu=torch.tensor(lens, dtype=torch.int64),
                            extend_seq_lens_cpu=qs, req_pool_indices_cpu=torch.tensor(rows), seq_lens=seq,
                            req_pool_indices=req, positions=pos, out_cache_loc=locations, attn_cp_metadata=None)
                        extend = None
                        if mode != "decode":
                            cpu = kp._kpool_cpu_plan(batch, factor, 64)
                            extend = kp._kpool_plan_to_gpu(cpu, batch, physical, physical, expanded, req,
                                factor, 64, TopkTransformMethod.PAGED)
                        metadata = SimpleNamespace(cache_seqlens_int32=seq, real_page_table=physical,
                            page_table_1=req_table[req], dsa_seqlens_expanded=expanded,
                            kpool_write_plan=None, kpool_extend_plan=extend, pooled_cache_seqlens_int32=pooled_lens,
                            pooled_topk_v2_plan=plan, pooled_real_page_table=pooled,
                            pooled_paged_mqa_schedule_metadata=schedule, pooled_index_kpool=factor,
                            cu_seqlens_q=torch.tensor([0, *torch.tensor(qs).cumsum(0).tolist()], device="cuda", dtype=torch.int32),
                            topk_indices_offset=None, token_to_batch_idx=query_to_batch,
                            prefill_cp_sharded=False)
                        ix = DSAIndexerMetadata(metadata, TopkTransformMethod.PAGED)
                        backend.get_indexer_metadata = lambda layer_id, forward_batch: ix
                        keys = (torch.randn((pages, 64, dim), device="cuda", dtype=torch.float32) * 0.3).to(torch.float8_e4m3fn)
                        scales = torch.rand((pages, 64), device="cuda", dtype=torch.float32) * 0.1 + 0.01
                        initial_cache = torch.cat((keys.view(torch.uint8).reshape(pages, -1), scales.view(torch.uint8)), dim=1)
                        initial_k, initial_score = torch.randn_like(tail_k), torch.randn_like(tail_score)
                        x = torch.randn((sum(qs), hidden), device="cuda")
                        q_lora = torch.randn((sum(qs), rank), device="cuda")
                        for name, value in dict(lengths=seq, queries=torch.tensor(qs, dtype=torch.int32), rows=req,
                                positions=pos, cache_loc=locations, x=x, q_lora=q_lora, initial_index=initial_cache,
                                initial_k=initial_k, initial_score=initial_score, expanded=expanded,
                                physical=physical, pooled=pooled, pooled_lens=pooled_lens).items():
                            save(sp, name, value)
                        if schedule is not None:
                            save(sp, "schedule", schedule)
                        if extend is not None and extend.ragged_total_k_rows:
                            save(sp, "ragged_pages", extend.ragged_concat_page_table)
                        for repeat in range(5):
                            cache.copy_(initial_cache); tail_k.copy_(initial_k); tail_score.copy_(initial_score)
                            selected = obj._forward_cuda_impl(x, q_lora, pos, batch, 0)
                            save(sp, f"ref{repeat}", selected)
                        save(sp, "index", cache); save(sp, "tail_k", tail_k); save(sp, "tail_score", tail_score)
                        if extend is not None and extend.ragged_total_k_rows and max(lens) > topk:
                            save(sp, "ragged_key", extend.ragged_k_u8[:extend.ragged_total_k_rows])
                            save(sp, "ragged_scale", extend.ragged_k_scale[:extend.ragged_total_k_rows])
                records.append(dict(heads=heads, factor=factor, rounded=rounded, mode=mode, batch=batch_size))
                print(prefix, records[-1], flush=True)

file = out / "fixture.safetensors"
save_file(tensors, file)
(out / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: file.name for k in tensors}}) + "\n")
(out / "identity.json").write_text(json.dumps(dict(pin=PIN, cases=records, references_per_input=5,
    sources={r: hashlib.sha256((source / r).read_bytes()).hexdigest() for r in sources},
    sha256=hashlib.sha256(file.read_bytes()).hexdigest()), indent=2) + "\n")
print(f"PASS recorded {len(records)} complete pinned pooled-indexer forwards", flush=True)
