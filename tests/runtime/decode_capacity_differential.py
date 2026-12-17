#!/usr/bin/env python3
"""Ordinary/speculative decode page requirements against SGLang, CPU only."""
from __future__ import annotations

import ast
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    path = "python/sglang/srt/managers/schedule_batch.py"
    source = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"])
    cls = next(n for n in ast.parse(source).body
               if isinstance(n, ast.ClassDef) and n.name == "ScheduleBatch")
    names = ("new_tokens_required_next_decode", "_new_tokens_required_next_decode_spec_v2")
    methods = [next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
               for name in names]
    reserve = 1
    # No beam serving in native. Only scalar runtime dependencies are supplied;
    # the ordinary/speculative branch and page arithmetic run unchanged.
    namespace = dict(ceil_align=lambda n, p: (n + p - 1) // p * p,
                     get_alloc_reserve_per_decode=lambda: reserve,
                     num_beam_member_rows=lambda reqs: 0)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), *methods], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), namespace)

    class Batch:
        new_tokens_required_next_decode = namespace[names[0]]
        _new_tokens_required_next_decode_spec_v2 = namespace[names[1]]

    inputs, expected = [], []
    for page, reserve in itertools.product((1, 4, 16, 64, 256), (1, 2, 6, 16, 128)):
        for committed in sorted({0, 1, page - 1, page, page + 1, 2 * page - 1, 2 * page}):
            for allocated in sorted({committed, (committed + page - 1) // page * page,
                                     committed + 1, committed + reserve,
                                     committed + 2 * reserve}):
                batch = Batch()
                batch.token_to_kv_pool_allocator = SimpleNamespace(page_size=page)
                batch.spec_algorithm = SimpleNamespace(is_none=lambda: reserve == 1)
                batch.reqs = [SimpleNamespace(kv=SimpleNamespace(
                    kv_committed_len=committed, kv_allocated_len=allocated))]
                expected.append(batch.new_tokens_required_next_decode())
                inputs.append(f"{page} {reserve} {committed} {allocated}\n")
    output = subprocess.check_output([sys.argv[1]], input="".join(inputs), text=True)
    actual = [int(line) for line in output.splitlines()]
    if len(sys.argv) > 2:
        evidence = Path(sys.argv[2])
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "cases.txt").write_text("".join(inputs))
        (evidence / "native.txt").write_text(output)
        (evidence / "upstream.json").write_text(json.dumps(expected) + "\n")
    if actual != expected:
        for i, (native, upstream) in enumerate(itertools.zip_longest(actual, expected)):
            if native != upstream:
                print(f"FAIL case {i}: native={native} upstream={upstream}")
        return 1
    print(f"{len(actual)}/{len(expected)} decode requirements match upstream {PIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
