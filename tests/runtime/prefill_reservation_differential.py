#!/usr/bin/env python3
"""CPU differential of PrefillAdder running reservations against SGLang's code.

Pass the native replay executable, optionally an output directory. Set
QVAC_GRID_TEST_UPSTREAM_SOURCE to a reference checkout containing the tested
commit. Executes the reference method directly from that git tree.
"""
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


def main() -> int:
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    path = "python/sglang/srt/managers/schedule_policy.py"
    source = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"])
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PrefillAdder")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_get_running_request_total_token_offset")
    clip = next(n for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "CLIP_MAX_NEW_TOKENS"
                        for t in n.targets))
    namespace = {"os": SimpleNamespace(environ={})}
    exec(compile(ast.Module(body=[clip, method], type_ignores=[]), path, "exec"), namespace)
    reference = namespace[method.name]
    inputs, expected = [], []
    for ratio, ignore_eos, maximum in itertools.product(
            (0.0, 0.1, 0.5, 1.0), (False, True), (1, 32, 4095, 4096, 4097, 8192)):
        for generated in sorted({0, maximum // 2, maximum - 1, maximum}):
            req = SimpleNamespace(sampling_params=SimpleNamespace(
                ignore_eos=ignore_eos, max_new_tokens=maximum), output_ids=[0] * generated)
            expected.append(reference(SimpleNamespace(new_token_ratio=ratio), req))
            inputs.append(f"{ratio} {int(ignore_eos)} {maximum} {generated}\n")
    output = subprocess.check_output([sys.argv[1]], input="".join(inputs), text=True)
    actual = [float(line) for line in output.splitlines()]
    if len(sys.argv) > 2:
        evidence = Path(sys.argv[2])
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "cases.txt").write_text("".join(inputs))
        (evidence / "native.txt").write_text(output)
        (evidence / "upstream.json").write_text(json.dumps(expected) + "\n")
    if actual != expected:
        for case, native, upstream in zip(inputs, actual, expected):
            if native != upstream:
                print(f"FAIL {case.strip()}: native={native} upstream={upstream}")
        return 1
    print(f"{len(actual)}/{len(expected)} reservations match upstream {PIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
