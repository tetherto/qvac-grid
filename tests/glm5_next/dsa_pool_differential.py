"""DSA storage / host pooled-write plan vs unmodified SGLang methods."""
import ast
import builtins
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from typing import List, NamedTuple, Optional

import torch
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
if not (source / ".git").exists():
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
    sys.exit(77)
pin = SGLANG_COMMIT


def pinned(path):
    return subprocess.check_output(["git", "-C", str(source), "show", f"{pin}:python/sglang/{path}"], text=True)


def definitions(path, names):
    tree = ast.parse(pinned(path))
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    return compile(ast.fix_missing_locations(ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes,
        type_ignores=[])), f"{pin}:{path}", "exec")


env = dict(torch=torch, dataclass=dataclass, field=field, NamedTuple=NamedTuple,
           nullcontext=nullcontext, List=List, Optional=Optional,
           GPU_MEMORY_TYPE_KV_CACHE="kv")
exec(definitions("srt/layers/attention/dsa/kpool_plan.py", ["_KPoolCpuPlan", "_KPoolDecompose", "_decompose_compress",
     "_append_compress_rows", "_append_local_rows", "_kpool_cpu_plan"]), env)
exec(definitions("srt/mem_cache/index_key_cache.py", ["IndexKeyCache"]), env)
pool_tree = ast.parse(pinned("srt/mem_cache/memory_pool.py"))
pool_class = next(n for n in pool_tree.body if isinstance(n, ast.ClassDef) and n.name == "DSATokenToKVPool")
methods = [n for n in pool_class.body if isinstance(n, ast.FunctionDef) and n.name in
           {"_init_kpool_compress_tail_buffers", "_should_allocate_index_layer"}]
assert len(methods) == 2
exec(compile(ast.Module(body=methods, type_ignores=[]), "pinned DSATokenToKVPool methods", "exec"), env)
# The checkout's class constants and index-K byte layout, as a bare class: the
# sizing method and the fixture pool below read them from DSATokenToKVPool.
layout = {"quant_block_size", "index_k_with_scale_buffer_dtype", "use_fp4_indexer",
          "index_bytes_per_token_for", "index_key_bytes_per_token"}
members = [n for n in pool_class.body
           if isinstance(n, ast.FunctionDef) and n.name in layout
           or isinstance(n, ast.Assign) and {t.id for t in n.targets} <= layout]
assert len(members) == len(layout), [ast.dump(n)[:40] for n in members]
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ClassDef(
    name="DSATokenToKVPool", bases=[], keywords=[], body=members, decorator_list=[], type_params=[])],
    type_ignores=[])), "pinned DSATokenToKVPool layout", "exec"), env)

# Execute the checkout's sizing method with an ordinary CUDA/unsharded fixture
# context. Its imports see only the context adapters below; arithmetic and
# compact-global-layer selection remain the original method bodies.
pool_config = ast.parse(pinned("srt/model_executor/pool_configurator.py"))
default_pool = next(n for n in pool_config.body if isinstance(n, ast.ClassDef) and n.name == "DefaultPoolConfigurator")
sizing = next(n for n in default_pool.body if isinstance(n, ast.FunctionDef) and n.name == "_compute_dsa_indexer_cell_size")
cache_layers = next(n for n in pool_config.body if isinstance(n, ast.FunctionDef) and n.name == "_get_dsa_cache_layer_ids")
memory = SimpleNamespace(enable_hisparse=False, enable_unified_cache_external_linker=False)
def fixture_import(name, *args, **kwargs):
    if name == "sglang.srt.mem_cache.kv_cache_configurator":
        return SimpleNamespace(_should_elide_dsa_index_k=env["_should_elide_dsa_index_k"])
    if name == "sglang.srt.layers.cp.utils":
        return SimpleNamespace(get_glm_dsa_cp_layer_shard_info=lambda kvc: (None, 1),
                               get_layer_shard_range=None)
    return builtins.__import__(name, *args, **kwargs)
env.update(__builtins__=dict(vars(builtins), __import__=fixture_import), _is_npu=False,
    ceil_div=lambda a, b: (a + b - 1) // b, get_memory=lambda: memory,
    get_exec=lambda: SimpleNamespace(kernel=SimpleNamespace(enable_fp4_indexer=False)),
    get_dsa_index_head_dim=lambda config: 128, get_dsa_index_kpool=lambda config: config.kpool,
    dsa_layer_skips_topk=lambda config, layer: bool(config.skip.get(layer, False)))
exec(definitions("srt/mem_cache/kv_cache_configurator.py", ["_should_elide_dsa_index_k"]), env)
exec(compile(ast.fix_missing_locations(ast.Module(body=[
    ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
    sizing, cache_layers], type_ignores=[])), "pinned DSA pool sizing", "exec"), env)

rng = random.Random(9053)
cases = []
for kpool in [1, 2, 4, 8]:
    for tail_extra in [0, 5]:
        for skip in [[0, 0, 0], [0, 1, 0], [1, 1, 1]]:
            lengths = [1, kpool - 1 or 1, kpool, kpool + 1, 255, 256, 257, 2047, 2048, 2049, 8195]
            queries = [rng.randint(1, min(n, 37)) for n in lengths]
            cases.append(dict(size=3 * 64 * kpool, page_size=64 * kpool, kv_lora_rank=16,
                              rope_dim=0 if tail_extra == 0 else 8, kpool=kpool, tail_extra=tail_extra,
                              requests=16, layer_ids=[3, 7, 11], skip=skip,
                              lengths=lengths, queries=queries, rows=list(range(1, len(lengths) + 1))))
# Prefix/chunk boundaries, partial pools composed entirely of existing tails,
# full-page transitions and arbitrary allocator row order.
for _ in range(60):
    kpool = rng.choice([2, 4, 8, 16])
    lengths = [rng.randint(1, 8193) for _ in range(rng.randint(1, 8))]
    queries = [rng.randint(1, min(n, 129)) for n in lengths]
    cases.append(dict(size=128 * kpool, page_size=64 * kpool, kv_lora_rank=9, rope_dim=0,
                      kpool=kpool, tail_extra=rng.randint(0, 5), requests=16,
                      layer_ids=[0, 4], skip=[0, 1], lengths=lengths, queries=queries,
                      rows=rng.sample(range(1, 17), len(lengths))))

for index, case in enumerate(cases):
    case["draft_layers"] = index % 3 + 1

proc = subprocess.run([sys.argv[1]], input="\n".join(map(json.dumps, cases)) + "\n",
                      text=True, capture_output=True, check=True)
results = [json.loads(line) for line in proc.stdout.splitlines()]
assert len(results) == len(cases)
for case, native in zip(cases, results, strict=True):
    layout = env["DSATokenToKVPool"]
    pool = SimpleNamespace(page_size=case["page_size"], index_kpool=case["kpool"], index_head_dim=128,
                           quant_block_size=layout.quant_block_size, custom_mem_pool=None,
                           layer_num=len(case["layer_ids"]), use_fp4_indexer=layout.use_fp4_indexer,
                           index_bytes_per_token=layout.index_bytes_per_token_for(128, layout.use_fp4_indexer),
                           memory_saver_adapter=SimpleNamespace(region=lambda _: nullcontext()),
                           index_k_with_scale_buffer_dtype=layout.index_k_with_scale_buffer_dtype,
                           device="cpu", skip_topk_layers=case["skip"])
    pool._should_allocate_index_layer = lambda i: env["_should_allocate_index_layer"](pool, i)
    ref_index = env["IndexKeyCache"](pool, case["size"]).buffer
    env["_init_kpool_compress_tail_buffers"](pool, case["kpool"], case["kpool"] > 1, case["tail_extra"],
                                           128, pool.layer_num, "cpu", case["requests"])
    ref_kv = [torch.zeros((case["size"] + case["page_size"], 1, case["kv_lora_rank"] + case["rope_dim"]),
                          dtype=torch.bfloat16) for _ in case["layer_ids"]]
    tails = [] if pool._compress_tail_k is None else pool._compress_tail_k
    assert native.pop("kv_shapes") == [list(t.shape) for t in ref_kv]
    assert native.pop("index_shapes") == [list(t.shape) for t in ref_index]
    assert native.pop("tail_shapes") == [list(t.shape) for t in tails]
    assert native.pop("bytes") == sum(t.numel() * t.element_size() for t in ref_kv + ref_index + tails * 2)
    config = SimpleNamespace(kpool=case["kpool"], skip=dict(zip(case["layer_ids"], case["skip"])))
    kvc = SimpleNamespace(model_config=SimpleNamespace(hf_config=config), is_draft_worker=False,
        server_args=SimpleNamespace(enable_hisparse=False),
        mambaish_config=SimpleNamespace(full_attention_layer_ids=case["layer_ids"]),
        layer_info=SimpleNamespace(start_layer=min(case["layer_ids"]), end_layer=max(case["layer_ids"]) + 1))
    index_cell = env["_compute_dsa_indexer_cell_size"](None, kvc=kvc, num_layers=len(case["layer_ids"]))
    latent_cell = sum(t.numel() * t.element_size() for t in ref_kv) // (case["size"] + case["page_size"])
    assert native.pop("cell_bytes") == latent_cell + index_cell
    draft_index_cell = env["_compute_dsa_indexer_cell_size"](
        None, kvc=kvc, num_layers=case["draft_layers"], allocate_all_layers=True)
    draft_latent_cell = latent_cell * case["draft_layers"] // len(case["layer_ids"])
    assert native.pop("draft_cell_bytes") == latent_cell + index_cell + draft_latent_cell + draft_index_cell
    if case["kpool"] > 1:
        batch = SimpleNamespace(batch_size=len(case["lengths"]), seq_lens_cpu=torch.tensor(case["lengths"]),
                                extend_seq_lens_cpu=case["queries"], req_pool_indices_cpu=torch.tensor(case["rows"]))
        ref_plan = asdict(env["_kpool_cpu_plan"](batch, case["kpool"], 64))
        assert native == ref_plan, (case, native, ref_plan)
    else:
        assert not native
print(f"PASS {len(cases)} pinned DSA pool shapes/bytes, sizing coefficients and pooled prefix/chunk/page/tail plans; lifecycle smoke passes")
