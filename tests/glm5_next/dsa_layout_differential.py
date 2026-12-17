"""Model-owned DSA storage mapping vs SGLang's config and index-share rule."""
import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

nextn = sys.argv[2:] == ["--nextn"]
assert len(sys.argv) == 2 or nextn

source = Path(os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE", ""))
if not (source / ".git").exists():
    print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
    sys.exit(77)
pin = SGLANG_COMMIT

def tree(path):
    return ast.parse(subprocess.check_output(["git", "-C", str(source), "show",
        f"{pin}:python/sglang/srt/{path}"], text=True))

class Base:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

env = dict(PretrainedConfig=Base, GlmOcrVisionConfig=Base,
           KimiLinearCacheParams=object, KimiLinearStateShape=object,
           is_deepseek_dsa=lambda config: True)
exec("from typing import *", env)
nodes = [n for n in tree("configs/glm5_next.py").body if isinstance(n, (ast.Assign, ast.ClassDef))]
nodes += [n for n in tree("configs/model_config.py").body
          if isinstance(n, ast.FunctionDef) and n.name == "dsa_layer_skips_topk"]
exec(compile(ast.Module(body=nodes, type_ignores=[]), "pinned GLM DSA layout", "exec"), env)

if nextn:
    # Execute the reference draft/target pool selectors, without allocating CUDA
    # storage or importing the serving runtime. The pool turns None into
    # all-False (owned index storage), independently of the MLA carry policy.
    builder = next(n for n in ast.walk(tree("mem_cache/kv_cache_configurator.py"))
                   if isinstance(n, ast.FunctionDef) and n.name == "_build_hybrid_linear_kv_pool")
    layer_expr = builder.body[0].value
    skip_expr = next(n.value for n in ast.walk(builder)
                     if isinstance(n, ast.keyword) and n.arg == "skip_topk_layers")
    pool = next(n for n in tree("mem_cache/memory_pool.py").body
                if isinstance(n, ast.ClassDef) and n.name == "DSATokenToKVPool")
    storage_expr = next(n.value for n in ast.walk(pool)
                        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and
                            t.attr == "skip_topk_layers" for t in n.targets))

    def select(expr, **context):
        return eval(compile(ast.Expression(expr), "pinned draft DSA pool selector", "eval"), env, context)

cases = []
base = dict(num_hidden_layers=12, kv_lora_rank=512, qk_rope_head_dim=0,
            index_head_dim=128, index_kpool=4, index_kpool_compress=True)
policies = [{}, {"index_topk_freq": 3}, {"index_topk_freq": None},
    {"index_topk_freq": 3, "index_skip_topk_offset": 4},
    {"index_topk_pattern": "FFFSSFFS"}, {"index_topk_pattern": ["F", "S"]},
    {"cli_factor": 2, "index_topk_pattern": "SSSSSSSSSSSS"},
    {"indexer_types": ["full", "shared", "shared", "full"]},
    {"indexer_types": [], "cli_factor": 2}, {"cli_factor": None}]
for factor in (1, 2, 4, 8, 16):
    for policy in policies:
        text = base | policy | dict(index_kpool=factor, index_kpool_compress=factor > 1)
        for layers in (None, ["deepseek_sparse_attention" if i in (0, 1, 4, 9)
                              else "linear_attention" for i in range(12)]):
            value = copy.deepcopy(text)
            if layers:
                value["layer_types"] = layers
            cases.append((dict(text_config=value), 64 * factor, factor % 3))
model = os.environ.get("QVAC_GRID_TEST_GLM5_NEXT_MODEL")
if model:
    config = json.loads((Path(model) / "config.json").read_text())
    ref = env["Glm5NextConfig"](**config).text_config
    cases.append((config, 64 * getattr(ref, "index_kpool", 1), 0))

if nextn:
    # These policies are invalid for target producers, but draft pool
    # ownership deliberately does not consult them.
    for policy in ({"index_topk_freq": 0}, {"index_skip_topk_offset": 0}, {"cli_factor": 0}):
        cases.append((dict(text_config=base | policy), 256, 4))

payload = "\n".join(json.dumps(dict(config=json.dumps(c), page_size=p, tail_extra=t, nextn=nextn)) for c, p, t in cases) + "\n"
result = subprocess.run([sys.argv[1], "--model-layout"], input=payload, text=True,
                        capture_output=True, check=True)
rows = [json.loads(line) for line in result.stdout.splitlines()]
assert len(rows) == len(cases)
for (config, page, tail), native in zip(cases, rows, strict=True):
    ref = env["Glm5NextConfig"](**config).text_config
    if nextn:
        runner = SimpleNamespace(is_draft_worker=True,
            mambaish_config=ref, model_config=SimpleNamespace(hf_config=ref))
        layers = select(layer_expr, self=runner)
        skip = select(skip_expr, self=runner, full_attention_layer_ids=layers)
        expected_skip = select(storage_expr, skip_topk_layers=skip, layer_num=len(layers))
        assert native.pop("layers") == layers
        assert native.pop("skip") == expected_skip
    else:
        assert native.pop("layers") == ref.full_attention_layer_ids
        assert native.pop("skip") == [int(env["dsa_layer_skips_topk"](ref, i)) for i in ref.full_attention_layer_ids]
    assert native.pop("cell_bytes") > 0  # coefficient differential is in dsa_pool_differential
    assert native == dict(kv_dim=ref.kv_lora_rank + ref.qk_rope_head_dim,
        index_dim=ref.index_head_dim, factor=getattr(ref, "index_kpool", 1),
        compress=int(getattr(ref, "index_kpool_compress", False)), tail_extra=tail, size=0, requests=0)
for policy in (() if nextn else ({"index_topk_freq": 0}, {"index_skip_topk_offset": 0}, {"cli_factor": 0})):
    config = dict(text_config=base | policy)
    ref = env["Glm5NextConfig"](**config).text_config
    try:
        for i in ref.full_attention_layer_ids:
            env["dsa_layer_skips_topk"](ref, i)
    except AssertionError:
        pass
    else:
        raise AssertionError("invalid policy was not rejected by pinned source")
    p = subprocess.run([sys.argv[1], "--model-layout"],
        input=json.dumps(dict(config=json.dumps(config), page_size=256, tail_extra=0)) + "\n",
        text=True, capture_output=True)
    assert p.returncode != 0
print(f"PASS {len(cases)} pinned {'draft' if nextn else 'target'} model-to-DSA descriptors"
      + ("" if nextn else " and three matching index-share policy rejections"))
