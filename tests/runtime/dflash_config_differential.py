"""Checkpoint contract differential against SGLang's hash-checked definitions."""
import ast
import copy
import dataclasses
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import types
from typing import Any, List, Optional

from numbers import Integral
from collections.abc import Sequence
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SHA = "296c47d4ba6a769535767ba2aad94c558419583aa8be0f3c85db88457816c3fb"


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: QVAC_GRID_TEST_UPSTREAM_SOURCE required")
        return 77
    path = Path(source) / "python/sglang/srt/speculative/dflash_utils.py"
    if not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: missing target dflash_utils.py")
        return 77
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA, (PIN, path)
    names = {"_cfg_get", "_get_text_config", "_get_dflash_config", "_parse_optional_int",
             "_parse_dflash_is_mla", "validate_dflash_mla_draft_config", "DFlashDraftConfig",
             "parse_dflash_draft_config", "build_target_layer_ids",
             "get_dflash_layer_types", "get_dflash_attention_sliding_window_size"}
    nodes = [n for n in ast.parse(raw).body
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == names
    module = types.ModuleType("dflash_config_oracle")
    sys.modules[module.__name__] = module
    ns = module.__dict__
    ns.update(Any=Any, List=List, Optional=Optional, Integral=Integral, Sequence=Sequence,
              dataclass=dataclasses.dataclass, DEFAULT_DFLASH_MASK_TOKEN="<|MASK|>",
              _DFLASH_ATTENTION_MODES=frozenset({"gqa", "mha", "mla"}),
              _DFLASH_MLA_ROPE_TYPES=frozenset({"default", "yarn", "deepseek_yarn"}))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), ns)
    cases = []

    def add(config, op="parse", **kw):
        cases.append(dict(config=config, op=op, **kw))

    add({})
    add(None)
    add({"text_config": None, "num_hidden_layers": 8})
    values = [None, False, True, -1, 0, 1, 2, 3, 16, 2.9, "16", " +16 ", "1_024", "-1", "", [], {}]
    integer_fields = ["num_target_layers", "block_size", "conv_kernel_size", "conv_group_size",
                      "selector_rank", "selector_top_k", "mask_token_id"]
    for field, v in itertools.product(integer_fields, values):
        for nested in (True, False):
            cfg = {"num_hidden_layers": 4, field: 7}
            if nested:
                cfg["dflash_config"] = {field: v}
            else:
                cfg[field] = v
            add(cfg)
    for v in values:
        add({"num_hidden_layers": v})
        add({"num_hidden_layers": 4, "text_config": {"num_hidden_layers": v}})
    for a, b in itertools.product([None, 0, 1, 2, "4"], repeat=2):
        for first, second in [("conv_kernel_size", "conv_group_size"), ("selector_rank", "selector_top_k")]:
            add({"dflash_config": {first: a, second: b}})
    for field in ["output_multiplier", "final_logit_softcapping", "attention_sink_bias", "attention_value_scale",
                  "mask_token", "target_layer_ids", "projector_type"]:
        for v in values + [0.125, -0.5, "nan", "nan(1)", "inf", "1e-2", "0x1p2", "m", [1, 2], [2, 2], ["1", 3.7, True]]:
            add({"num_hidden_layers": 4, "dflash_config": {field: v}})
    for cfg in [None, 42, "x", [], [["block_size", 32]], [["block_size", 8], ["block_size", 16]], [["block_size"]],
                [[1, 4], ["block_size", 16]], ["ab", ["block_size", 16]], [[[], 4], ["block_size", 16]]]:
        add({"dflash_config": cfg})
    for modes in [None, [], ["GQA"], ["mla"] * 4, ["gqa", "mha"] * 2,
                  ["mla", "mha"] * 2, ["invalid"] * 4, "gqa", [None] * 4]:
        for layers in [None, 1, 4]:
            add({"num_hidden_layers": layers, "dflash_config": {"attention_modes": modes}})
    for mode, sink, scale in itertools.product(["gqa", "mha", "mla", "MLA", "bad", None], [False, True], [None, 0, 1.25]):
        add({"dflash_config": {"attention_mode": mode, "attention_sink_bias": sink, "attention_value_scale": scale}})
    add({"dflash_config": {"attention_mode": "gqa", "attention_modes": None}})
    domino = dict(projector_type="domino", shift_label=False, pure_draft_prefix_len=1, gru_hidden_dim=128, emb_dim=64, block_size=16)
    add({"dflash_config": domino})
    for field, v in itertools.product(domino, values):
        d = dict(domino, **{field: v})
        add({"dflash_config": d})
        add({"dflash_config": d, "emb_dim": 64})
    # Freeze precedence, duplicate/out-of-order captures, and deferred bounds.
    rng = random.Random(999)
    for _ in range(300):
        cfg = {"num_hidden_layers": rng.randint(1, 16), "dflash_config": {"block_size": rng.randint(1, 64)}}
        if rng.choice([False, True]):
            cfg["dflash_config"]["target_layer_ids"] = [rng.randint(-1, 64) for _ in range(rng.randint(0, 8))]
        add(cfg)
        add(cfg, "layers", target=rng.randint(-1, 64), draft=rng.choice([None, 1, 4, 9]))
    for cfg in [{}, {"num_hidden_layers": 4}, {"block_size": 16}, {"target_layer_ids": [3, 1, 1]}]:
        add(cfg, "require")
        for fallback in [None, 0, 16]:
            add(cfg, "block", default=fallback)
    mla = dict(kv_lora_rank=512, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    for field in mla:
        d = dict(mla); del d[field]
        add(d, "mla")
        d[field] = None; add(d, "mla")
        d[field] = 0; add(d, "mla")  # Validation checks presence, not positivity.
    for bias, rope in itertools.product([False, True, None, 0, 1, "false"],
            [None, {}, {"type": "yarn"}, {"rope_type": "default"}, {"rope_type": "deepseek_yarn"},
             {"type": "linear"}, {"rope_type": None}, {"rope_type": "yarn", "type": "linear"}]):
        d = dict(mla, attention_bias=bias, rope_scaling=rope)
        add(d, "mla")
        add({"text_config": d}, "mla")
        add(dict(d, rope_parameters={"rope_type": "default"}), "mla")

    for layer_types, nested in itertools.product(
            [None, [], ["full_attention"], ["sliding_attention"], ["full_attention", "sliding_attention"],
             "sliding_attention", [None, 3], ["unknown"], 3, {}, ["sliding_attention", {}]],
            [False, True]):
        for window in values:
            cfg = dict(layer_types=layer_types, sliding_window=window)
            if nested:
                cfg = dict(text_config=cfg, layer_types=["sliding_attention"], sliding_window=8192)
            add(cfg, "layer_types")
            for checkpoint_window in [False, True]:
                cfg["dflash_config"] = {"swa_window_size": 2048}
                add(copy.deepcopy(cfg), "window", checkpoint_window=checkpoint_window)
    for cfg in [{}, {"text_config": None, "layer_types": ["sliding_attention"], "sliding_window": 16},
                {"text_config": {}, "layer_types": ["sliding_attention"], "sliding_window": 16},
                {"layer_types": ["sliding_attention"], "dflash_config": {}},
                {"layer_types": ["sliding_attention"], "dflash_config": {"swa_window_size": None}},
                {"layer_types": ["sliding_attention"], "dflash_config": {"swa_window_size": "32"}}]:
        for checkpoint_window in [False, True]:
            add(cfg, "window", checkpoint_window=checkpoint_window)

    def oracle(case):
        if case["op"] == "layer_types":
            return ns["get_dflash_layer_types"](case["config"])
        if case["op"] == "window":
            # Model-layout classification is a separate hook, not a shared
            # model-name branch. Exercise both outcomes of the predicate.
            ns["is_nemotron_35_draft_config"] = lambda _: case["checkpoint_window"]
            return ns["get_dflash_attention_sliding_window_size"](case["config"])
        if case["op"] == "mla":
            ns["validate_dflash_mla_draft_config"](case["config"])
            return True
        cfg = ns["parse_dflash_draft_config"](draft_hf_config=case["config"])
        if case["op"] == "require":
            return cfg.require_num_layers()
        if case["op"] == "block":
            return cfg.resolve_block_size(default=case["default"])
        if case["op"] == "layers":
            return cfg.resolve_target_layer_ids(target_num_layers=case["target"], draft_num_layers=case["draft"])
        return dataclasses.asdict(cfg)

    expected = []
    for case in cases:
        try:
            expected.append(oracle(copy.deepcopy(case)))
        except Exception as exc:
            expected.append({"error": str(exc)})
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                            text=True, capture_output=True, timeout=60, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(cases), result

    def same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
        if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
            return True
        return a == b

    errors = 0
    for case, got, want in zip(cases, actual, expected):
        # Invalid Python coercions have language-specific exception spelling;
        # rejection and every successful field/method result must match.
        if isinstance(want, dict) and "error" in want:
            assert isinstance(got, dict) and "error" in got, (case, got, want)
            errors += 1
        else:
            assert same(got, want), (case, got, want)
    print(f"PASS T {PIN}: {len(cases)} config/method cases ({errors} rejects)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
