#!/usr/bin/env python3
"""CPU differential of SGLang's held-row admission budget and NO_TOKEN latch.

Runs the unmodified Scheduler.get_num_allocatable_reqs and the latch
Scheduler._get_new_batch_prefill_raw assigns on NO_TOKEN
(PrefillAdder.batch_is_full_after_rejection) against the native replay.
"""
import ast
import hashlib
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
    assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip() == PIN
    path = "python/sglang/srt/managers/scheduler.py"
    raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"])
    assert (Path(root) / path).read_bytes() == raw
    policy_path = "python/sglang/srt/managers/schedule_policy.py"
    policy_raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{policy_path}"])
    assert (Path(root) / policy_path).read_bytes() == policy_raw
    cls = next(n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_num_allocatable_reqs")
    parallel = SimpleNamespace(pp_max_micro_batch_size=0)
    ns = dict(get_parallel=lambda: parallel)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), method], type_ignores=[])), path, "exec"), ns)
    admission = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_get_new_batch_prefill_raw")
    # The NO_TOKEN latch: running_batch.batch_is_full = adder.batch_is_full_after_rejection(req).
    latch = next(n.value for n in ast.walk(admission) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Attribute) and t.attr == "batch_is_full" for t in n.targets)
                 and isinstance(n.value, ast.Call)
                 and ast.unparse(n.value.func) == "adder.batch_is_full_after_rejection")
    latch_code = compile(ast.Expression(body=latch), path, "eval")
    adder_cls = next(n for n in ast.parse(policy_raw).body
                     if isinstance(n, ast.ClassDef) and n.name == "PrefillAdder")
    rejection = next(n for n in adder_cls.body if isinstance(n, ast.FunctionDef)
                     and n.name == "batch_is_full_after_rejection")
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), rejection], type_ignores=[])), policy_path, "exec"), ns)
    adder_type = type("PrefillAdder", (), {"batch_is_full_after_rejection": ns["batch_is_full_after_rejection"]})
    wire, expected = [], []
    for limit, running, free, held, pending, admitted_pending, beam, admitted in itertools.product(
            (1, 8), (0, 1), (0, 1, 4), (0, 1, 3), (0, 2), (0, 2), (0, 1, 4), (0, 1, 3)):
        parallel.pp_max_micro_batch_size = limit
        batch = SimpleNamespace(is_empty=lambda: running == 0)
        admitted_reqs = [object() for _ in range(admitted)]

        def pending_member_rows_of(reqs, admitted_reqs=admitted_reqs, admitted_pending=admitted_pending):
            assert reqs is admitted_reqs
            return admitted_pending

        scheduler = SimpleNamespace(req_to_token_pool=SimpleNamespace(available_size=lambda: free),
            running_batch=batch, beam_coordinator=SimpleNamespace(
                pending_member_rows=lambda batch: pending, pending_member_rows_of=pending_member_rows_of))
        budget = ns["get_num_allocatable_reqs"](scheduler, running, beam_width=beam or None,
                                               num_held_rows=held, admitted_reqs=admitted_reqs)
        adder = adder_type()
        adder.can_run_list, adder.running_batch = admitted_reqs, batch
        full = eval(latch_code, dict(adder=adder, req=object(), running_batch=batch))
        wire.append(f"{limit} {running} {free} {held} {pending} {admitted_pending} {beam} {admitted}\n")
        expected.append([budget, int(full)])
    result = subprocess.check_output([sys.argv[1]], input="".join(wire), text=True)
    native = [list(map(int, line.split())) for line in result.splitlines()]
    assert native == expected
    summary = dict(upstream=PIN, source_sha256=hashlib.sha256(raw).hexdigest(),
                   policy_sha256=hashlib.sha256(policy_raw).hexdigest(), cases=len(wire), exact=True)
    if len(sys.argv) > 2:
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
        (out / "reference.json").write_text(json.dumps(summary, indent=2) + "\n")
        (out / "cases.txt").write_text("".join(wire))
        (out / "native.txt").write_text(result)
        (out / "upstream.json").write_text(json.dumps(expected) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
