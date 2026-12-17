#!/usr/bin/env python3
"""DeepSeek scheduler retraction against the unmodified SGLang method."""
import ast
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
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
    batch = next(n for n in ast.parse(source).body
                 if isinstance(n, ast.ClassDef) and n.name == "ScheduleBatch")
    method = next(n for n in batch.body if isinstance(n, ast.FunctionDef)
                  and n.name == "_get_decode_retraction_order")
    method.decorator_list = []
    schedule = NS()
    ns = dict(List=list, Tuple=tuple, Req=object, sys=sys,
              get_schedule=lambda: schedule)
    exec(compile(ast.Module(body=[method], type_ignores=[]), path, "exec"), ns)
    rng = random.Random(390)
    inputs, expected = [], []
    for policy in ("length", "priority"):
        for low in (False, True):
            schedule.retraction_policy = policy
            schedule.schedule_low_priority_values_first = low
            for trial in range(64):
                count = (0, 1, 2, 3, 8, 16)[trial % 6]
                reqs, rows = [], []
                for _ in range(count):
                    prompt = rng.choice((1, 127, 128, 255, 256, 257, 8192))
                    output = rng.choice((0, 1, 2, 16, 64))
                    priority = rng.choice((None, -sys.maxsize - 1, -4, 0, 4, sys.maxsize))
                    reqs.append(NS(origin_input_ids=[1] * prompt,
                                   output_ids=[1] * output, priority=priority))
                    rows.append(f"{prompt} {output} {int(priority is not None)} {priority or 0}\n")
                inputs.append(f"{policy} {int(low)} {count}\n" + "".join(rows))
                expected.append(ns[method.name](reqs))
    result = subprocess.run([sys.argv[1]], input="".join(inputs), text=True,
                            capture_output=True, check=True)
    actual = [[int(i) for i in row.split()] for row in result.stdout.splitlines()]
    assert actual == expected, "DeepSeek retraction orders differ from pinned upstream"
    print(f"DeepSeek FULL+SWA retraction: {len(expected)}/{len(expected)} match {PIN}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
