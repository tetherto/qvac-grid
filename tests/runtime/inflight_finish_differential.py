#!/usr/bin/env python3
"""Compare native queued-row selection with SGLang's methods.

The reference counts each request's launched-but-unprocessed steps
(Req.inflight_steps, raised by ScheduleBatch.add_inflight_step at launch); the
queued forward's batch is launched through that unmodified method before
Scheduler._reqs_finishing_inflight selects the rows."""
from __future__ import annotations

import ast
import itertools
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def method(root, path, class_name, name):
    source = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"])
    cls = next(n for n in ast.parse(source).body
               if isinstance(n, ast.ClassDef) and n.name == class_name)
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    # Postponed annotations let the original method run without importing CUDA.
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), fn], type_ignores=[])
    namespace = {}
    exec(compile(ast.fix_missing_locations(module), path, "exec"), namespace)
    return namespace[name]


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    prefix = "python/sglang/srt/managers/"
    predicate = method(root, prefix + "schedule_batch.py", "Req", "next_output_finishes_by_length")
    select = method(root, prefix + "scheduler.py", "Scheduler", "_reqs_finishing_inflight")
    launch = method(root, prefix + "schedule_batch.py", "ScheduleBatch", "add_inflight_step")

    class Request:
        next_output_finishes_by_length = predicate

        def __init__(self, row, maximum, generated):
            self.rid = str(row)
            self.sampling_params = SimpleNamespace(max_new_tokens=maximum)
            self.output_ids = [0] * generated
            self.beam_group = None  # Beam search is not supported by native.
            self.inflight_steps = 0  # Req.__init__

    cases = [[]]
    for maximum in (0, 1, 2, 17, 64, 4096, 2**63 - 1):
        generated_values = {0, 1, 2, 16, 63}
        if maximum <= 4096:
            generated_values.update((max(0, maximum - 2), max(0, maximum - 1), maximum))
        for generated, member in itertools.product(sorted(generated_values), range(3)):
            cases.append([(maximum, generated, member)])
    rng = random.Random(390)
    for _ in range(256):
        rows = []
        for _ in range(rng.randrange(1, 9)):
            maximum = rng.choice((1, 2, 17, 64, 128))
            rows.append((maximum, rng.choice((0, maximum - 1, maximum)), rng.randrange(3)))
        cases.append(rows)

    inputs, expected = [], []
    for case in cases:
        reqs, queued = [], []
        for row, (maximum, generated, member) in enumerate(case):
            req = Request(row, maximum, generated)
            reqs.append(req)
            if member:
                queued.append(req if member == 1 else Request(row, maximum, generated))
        queued_batch = SimpleNamespace(reqs=queued)
        if queued:
            # The overlap loop's queued forward: launched, result not yet processed.
            launch(queued_batch)
        state = SimpleNamespace(enable_skip_finishing_decode=True,
            result_queue=[(queued_batch, None)] if queued else [])
        finishing = select(state, SimpleNamespace(reqs=reqs))
        expected.append(sum(1 << int(req.rid) for req in finishing))
        inputs.append(" ".join(map(str, [len(case), *(v for row in case for v in row)])) + "\n")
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
    print(f"{len(actual)}/{len(expected)} in-flight selections match upstream {PIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
