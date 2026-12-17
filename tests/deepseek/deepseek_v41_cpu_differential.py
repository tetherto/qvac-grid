#!/usr/bin/env python3
"""CPU mapping differential against actual SGLang methods, without GPU imports.

Only module construction, tensor storage, postprocessing and executor dispatch
are stubbed. The reference load_weights and its remapper execute unchanged.
Recording parameters expose names, expert/shard IDs and concatenation order.
This proves routing, not tensor arithmetic or serving parity.
"""
from __future__ import annotations

import ast
import concurrent.futures
import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import types
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
ROOT = Path(__file__).resolve().parents[2]


def source(root, path, pin=PIN):
    return subprocess.check_output(
        ["git", "-C", str(root), "-c", "gc.auto=0", "show", f"{pin}:python/sglang/{path}"],
        text=True)


def execute(nodes, namespace):
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), "pinned-upstream", "exec"), namespace)


def selected(text, names):
    return [n for n in ast.parse(text).body if getattr(n, "name", None) in names or
            (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in n.targets))]


class Tensor:
    dtype = "float8"
    shape = (1,)
    def __init__(self, values):
        self.values = values


class Struct:
    def __init_subclass__(cls, **kwargs):
        pass
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def main():
    upstream = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not upstream or not Path(upstream).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE is missing")
        return 0
    binary = sys.argv[1]
    stats = {"config_cases": 0, "loader_cases": 0, "loader_calls": 0, "engram_cases": 0}
    proc = subprocess.Popen([binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    def native(value):
        proc.stdin.write(json.dumps(value) + "\n")
        proc.stdin.flush()
        answer = proc.stdout.readline()
        assert answer, "native replay exited"
        return json.loads(answer)

    cfg_src = source(upstream, "srt/configs/deepseek_v41.py")
    ns = {"PretrainedConfig": type("PretrainedConfig", (), {}), "DeepseekV3Config": object}
    execute(selected(cfg_src, {"_VISION_FIELDS", "_config_dict", "normalize_deepseek_v41_config", "DeepseekV41Config"}), ns)
    configs = [{}, {"text_config": None, "vision_config": None},
               {"model_type": "outer", "architectures": ["DeepseekV41ForCausalLM"],
                "text_config": {"model_type": "inner", "hidden_size": 32, "q_head_norm": True},
                "hidden_size": 64, "q_head_norm": None},
               {"architectures": ["DeepseekV41ForCausalLM", "Other"]},
               {"text_config": {"model_type": "inner", "architectures": ["DeepseekV41ForCausalLM"]}},
               {"vision_config": {"max_wh_ratio": None, "hidden_size": 128}, "vision_dim": None}]
    for field, target in ns["_VISION_FIELDS"].items():
        configs.extend([{"vision_config": {field: 7}}, {"vision_config": {field: 7}, target: 9},
                        {"vision_config": {field: 7}, "text_config": {target: 11}}])
    for config in configs:
        expected = ns["normalize_deepseek_v41_config"](config)
        for defaults in [False, True]:
            want = copy.deepcopy(expected)
            if defaults:
                for key, value in vars(ns["DeepseekV41Config"]).items():
                    if not key.startswith("_") and key not in ("to_dict", "model_type"):
                        want.setdefault(key, list(value) if isinstance(value, tuple) else value)
                want["model_type"] = "deepseek_v41"
            got = native({"op": "config", "config": config, "defaults": defaults})
            assert got == want, (config, got, want)
            stats["config_cases"] += 1
    for config in [{"text_config": 1}, {"vision_config": 3}]:
        try:
            ns["normalize_deepseek_v41_config"](config)
        except (TypeError, ValueError):
            assert "error" in native({"op": "config", "config": config, "defaults": False})
            stats["config_cases"] += 1
        else:
            raise AssertionError("invalid fixture did not fail upstream")

    model_src = source(upstream, "srt/models/deepseek_v4.py")
    model = next(n for n in ast.parse(model_src).body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4ForCausalLM")
    methods = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in {"load_weights", "remap_weight_name_to_dpsk_hf_format"}]
    expert_src = source(upstream, "srt/layers/moe/fused_moe_triton/layer.py")
    expert_method = next(n for c in ast.parse(expert_src).body if isinstance(c, ast.ClassDef)
                         for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "make_expert_params_mapping")
    expert_cls = ast.ClassDef(name="FusedMoE", bases=[], keywords=[], body=[expert_method], decorator_list=[])
    def get_layer_id(name):
        parts = name.split(".")
        return int(parts[2]) if name.startswith("model.layers.") else None
    env = types.SimpleNamespace(SGLANG_OPT_FUSE_WQA_WKV=types.SimpleNamespace(get=lambda: fuse))
    quiet = types.SimpleNamespace(warning=lambda *a: None)
    scope = {"torch": types.SimpleNamespace(float8_e4m3fn="float8", cat=lambda xs, dim: Tensor(sum((x.values for x in xs), []))),
             "concurrent": concurrent, "envs": env, "_is_npu": False,
             "should_async_load": lambda x: False, "get_layer_id": get_layer_id,
             "is_wint4afp8_or_wint4a16_config": lambda x: False,
             "maybe_executor_submit": lambda **kw: kw["func"](*kw["func_args"], **kw.get("func_kwargs", {})),
             "_clone_if_runai_streamed_tensor": lambda x: x,
             "_fuse_deepseek_v4_wqkv_a_pair": lambda name, bucket: Tensor(bucket["q"].values + bucket["kv"].values),
             "logger": quiet, "log_info_on_rank0": lambda *a: None,
             "default_weight_loader": None}
    mapping = next(n for n in ast.parse(model_src).body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == "DEEPSEEK_V4_STACKED_PARAMS_MAPPING")
    execute([mapping, expert_cls, ast.ClassDef(name="UpstreamModel", bases=[], keywords=[], body=methods, decorator_list=[])], scope)
    for layers, experts in [(1, 2), (3, 5)]:
        for fuse in [False, True]:
            for reverse in [False, True]:
                for omit_expert in [False, True]:
                    names = ["embed.weight", "head.weight", "norm.weight", "vision.attn.wqkv.weight",
                             "aligner.weight", "image_newline", "mtp.0.wq_a.weight", f"layers.{layers}.attn.wq_b.weight",
                             "layers.0.ffn.gate.bias_vl", "layers.0.attn.rotary_emb.inv_freq", "unknown.weight"]
                    parameters = {"model.embed_tokens.weight", "lm_head.weight", "model.norm.weight"}
                    for layer in range(layers):
                        cp, pp = f"layers.{layer}", f"model.layers.{layer}"
                        for part in ["wq_a", "wkv", "wq_b", "wo_a", "wo_b"]:
                            for suffix, target in [("weight", "weight"), ("scale", "weight_scale_inv")]:
                                names.append(f"{cp}.attn.{part}.{suffix}")
                                dest = "wqkv_a" if fuse and part in ("wq_a", "wkv") else part
                                parameters.add(f"{pp}.self_attn.{dest}.{target}")
                        # Split compressor weights and fused compressor variant.
                        for base in ["attn.compressor", "attn.indexer.compressor"]:
                            names += [f"{cp}.{base}.wkv.weight", f"{cp}.{base}.wgate.weight"]
                            mapped = base.replace("attn.", "self_attn.")
                            if "indexer" in base:
                                parameters.update([f"{pp}.{mapped}.wkv.weight", f"{pp}.{mapped}.wgate.weight"])
                            else:
                                parameters.add(f"{pp}.{mapped}.wkv_gate.weight")
                        for part in ["w1", "w2", "w3"]:
                            for suffix, target in [("weight", "weight"), ("scale", "weight_scale_inv")]:
                                names.append(f"{cp}.ffn.shared_experts.{part}.{suffix}")
                                dest = "down_proj" if part == "w2" else "gate_up_proj"
                                parameters.add(f"{pp}.mlp.shared_experts.{dest}.{target}")
                                for expert in range(experts):
                                    names.append(f"{cp}.ffn.experts.{expert}.{part}.{suffix}")
                                    if not omit_expert:
                                        dest = "w2_" if part == "w2" else "w13_"
                                        parameters.add(f"{pp}.mlp.experts.{dest}{target}")
                        for ckpt, dest in [("engram.embed.weight", "engram.embed.weight"),
                                           ("engram.embed.scale", "engram.embed.scale"),
                                           ("engram.wkv.weight", "engram.wkv.weight"),
                                           ("engram.wkv.scale", "engram.wkv.weight_scale_inv"),
                                           ("engram.q_weight", "engram.q_weight"), ("engram.k_weight", "engram.k_weight"),
                                           ("ffn.gate.bias", "mlp.gate.e_score_correction_bias"),
                                           ("attn_norm.weight", "input_layernorm.weight"),
                                           ("ffn_norm.weight", "post_attention_layernorm.weight")]:
                            names.append(f"{cp}.{ckpt}")
                            parameters.add(f"{pp}.{dest}")
                    if reverse:
                        random.Random(42).shuffle(names)
                    calls = []
                    def param(name):
                        def record(parameter, tensor, *args, **kwargs):
                            shard = kwargs.get("shard_id", args[0] if args else "")
                            calls.append([name, str(shard), kwargs.get("expert_id", -1), tensor.values])
                        return types.SimpleNamespace(weight_loader=record)
                    obj = scope["UpstreamModel"]()
                    obj.named_parameters = lambda: [(name, param(name)) for name in parameters]
                    obj.config = types.SimpleNamespace(n_routed_experts=experts, num_hidden_layers=layers,
                                                       num_nextn_predict_layers=3, model_type="deepseek_v41")
                    obj.wo_a_fp8, obj.quant_config, obj.num_fused_shared_experts, obj.vision = True, None, 0, None
                    obj.model = types.SimpleNamespace(layers=[])
                    obj.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
                    obj.post_load_weights = lambda **kw: None
                    obj._prewarm_mhc_kernels = lambda: None
                    obj.load_weights([(name, Tensor([i])) for i, name in enumerate(names)])
                    routes = native({"op": "route", "layers": layers, "experts": experts, "fuse": fuse,
                                     "names": names, "parameters": sorted(parameters)})
                    assert isinstance(routes, list), routes
                    actual, pending = [], {}
                    for i, r in enumerate(routes):
                        if r["skip"]:
                            continue
                        if r["pair_part"]:
                            bucket = pending.setdefault(r["parameter"], {})
                            bucket[r["pair_part"]] = [i]
                            if len(bucket) < 2:
                                continue
                            order = ["q", "kv"] if "q" in bucket else ["kv", "gate"]
                            ids = sum((bucket[key] for key in order), [])
                            del pending[r["parameter"]]
                        else:
                            ids = [i]
                        actual.append([r["parameter"], r["shard"], r["expert"], ids])
                    assert not pending, pending
                    assert sorted(actual) == sorted(calls), (actual, calls)
                    stats["loader_cases"] += 1
                    stats["loader_calls"] += len(calls)

    engram_src = source(upstream, "srt/layers/engram.py")
    arg_src = source(upstream, "srt/arg_groups/engram_config.py")
    es = {"msgspec": types.SimpleNamespace(Struct=Struct)}
    execute(selected(arg_src, {"cols_per_rank"}), es)
    execute(selected(engram_src, {"_MILLER_RABIN_WITNESSES", "_is_prime", "_find_next_prime", "EngramLayout", "shard_range"}), es)
    for layers, ngram, heads, vocab in [(1, 2, 1, 2), (2, 4, 8, 101), (3, 3, 5, 211), (2, 4, 8, 16000000)]:
        c = types.SimpleNamespace(engram_layer_ids=list(range(layers)), engram_max_ngram_size=ngram,
                                  engram_n_heads=heads, engram_vocab_size=vocab, engram_head_dim=256,
                                  engram_num_embeddings=[0]*layers)
        layout = es["EngramLayout"].from_config(c)
        bounds = [list(layout.column_bounds(i)) for i in range(layers)]
        if vocab == 16000000:
            assert [b[-1] for b in bounds] == [384006168, 384016682]
        for tp in [1, 2, 3, 4, 5, 8]:
            expected = {"bounds": bounds, "shards": [list(es["shard_range"](b[-1], b, rank, tp))
                                                      for b in bounds for rank in range(tp)]}
            got = native({"op": "engram", "layers": layers, "ngram": ngram, "heads": heads, "vocab": vocab, "tp": tp})
            assert got == expected, (got, expected)
            stats["engram_cases"] += 1
    registry = os.environ.get("QVAC_GRID_TEST_MODEL_REGISTRY", str(ROOT / "registry/models.json"))
    assert native({"op": "registry", "path": registry}) is True
    proc.stdin.close()
    assert proc.wait() == 0
    print(json.dumps({"upstream": PIN, "status": "pass", **stats}, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
