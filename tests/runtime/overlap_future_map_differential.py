#!/usr/bin/env python3
"""Replay ordinary FutureMap stash/resolve against SGLang's definitions.

The relay runs the reference FutureMap.stash_bonus_tokens and its deferred-relay
hooks (takes_deferred_relay, flush_deferred_relay); ordinary decode never defers
a relay, so _deferred_relay stays None as FutureMap.__init__ leaves it."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SOURCE = "python/sglang/srt/managers/overlap_utils.py"


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    import torch
    torch.set_num_threads(1)
    source = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{SOURCE}"], text=True)
    nodes = ast.parse(source).body
    resolve = next(n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "resolve_forward_inputs")
    future = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == "FutureMap")
    names = ("stash_bonus_tokens", "takes_deferred_relay", "flush_deferred_relay")
    methods = [n for n in future.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in methods) == sorted(names)
    namespace = dict(torch=torch, _DEBUG_ASSERT=False)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), resolve, *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), SOURCE, "exec"), namespace)
    native = json.loads(subprocess.check_output([sys.argv[1]], text=True))
    relay_type = type("FutureMap", (), {name: namespace[name] for name in names})
    relay = relay_type()
    relay.output_tokens_buf = torch.empty(33, dtype=torch.int64)
    relay.spec_algo = SimpleNamespace(is_none=lambda: True)
    relay._deferred_relay = None
    comparisons = 0
    for case in native["cases"]:
        slots = torch.tensor(case["slots"], dtype=torch.int64)
        seeds = torch.tensor(case["seeds"], dtype=torch.int64)
        known = seeds >= 0
        relay.stash_bonus_tokens(slots[known], seeds[known])
        batch = SimpleNamespace(prefill_input_ids_cpu=None, input_ids=None,
                                req_pool_indices=slots, enable_overlap=True,
                                spec_algorithm=relay.spec_algo, spec_info=None)
        namespace["resolve_forward_inputs"](batch, relay)
        assert batch.input_ids.tolist() == case["resolved"], case
        relay.stash_bonus_tokens(slots, torch.tensor(case["published"], dtype=torch.int64))
        comparisons += len(case["slots"])
    print(json.dumps(dict(pin=PIN, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                          batches=len(native["cases"]), exact_tokens=comparisons, passed=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
