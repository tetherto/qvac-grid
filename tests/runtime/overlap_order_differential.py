#!/usr/bin/env python3
"""Compare SchedulerLoop's launch/result order with upstream's event_loop_overlap.

The replay binary runs SchedulerLoop with a host-only TpModelWorker and
prints, per epoch, the batch it launched and the order of launches ("L<id>")
and returned results ("P<id>"). This script runs the unmodified
Scheduler.event_loop_overlap (or event_loop_normal with --normal) and
should_process_last_batch_early on the same per-epoch batches (one loop
iteration per epoch) and requires the identical trace.

--consecutive-prefills exercises fixed 1/4/3 ingress partitions and the
uncollected final prefill's device token together with earlier host tokens.
--overlap-after-prefill sets native --disable-overlap-after-prefill and the
reference run's SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.

usage: overlap_order_differential.py REPLAY MODEL_DIR [EVIDENCE.json]
Needs QVAC_GRID_TEST_UPSTREAM_SOURCE (a reference git checkout containing the
tested commit) and a Qwen3.5 checkpoint directory (tokenizer only); skipped
without them.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
SCHEDULER = "python/sglang/srt/managers/scheduler.py"


def show(root, path):
    return subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{path}"], text=True)


def methods(source, names):
    cls = next(n for n in ast.parse(source).body
               if isinstance(n, ast.ClassDef) and n.name == "Scheduler")
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for fn in fns:
        # @DynamicGradMode() only selects torch's no-grad/inference mode.
        fn.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")], level=0), *fns], type_ignores=[])
    return module


def main():
    trace_phases = "--trace-phases" in sys.argv
    if trace_phases:
        sys.argv.remove("--trace-phases")
    consecutive = "--consecutive-prefills" in sys.argv
    if consecutive:
        sys.argv.remove("--consecutive-prefills")
    normal = "--normal" in sys.argv
    if normal:
        sys.argv.remove("--normal")
    speculative_prefill = "--speculative-prefill" in sys.argv
    if speculative_prefill:
        sys.argv.remove("--speculative-prefill")
    device_decode = "--device-prefill-decode" in sys.argv
    if device_decode:
        sys.argv.remove("--device-prefill-decode")
    # --enable-mixed-chunk: a mixed batch is an extend batch to the loop.
    mixed = "--mixed" in sys.argv
    if mixed:
        sys.argv.remove("--mixed")
    # --overlap-after-prefill: native --disable-overlap-after-prefill against
    # the reference should_process_last_batch_early with
    # SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.
    after_prefill = "--overlap-after-prefill" in sys.argv
    if after_prefill:
        sys.argv.remove("--overlap-after-prefill")
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    model = sys.argv[2] if len(sys.argv) > 2 else ""
    if not root or not Path(root).is_dir() or not model or not Path(model).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE and "
              "QVAC_GRID_TEST_QWEN3_5_MODEL")
        return 0
    command = ([sys.argv[1], model] + (["--normal"] if normal else []) +
                            (["--speculative-prefill"] if speculative_prefill else []) +
                            (["--device-prefill-decode"] if device_decode else []) +
                            (["--consecutive-prefills"] if consecutive else []) +
                            (["--mixed"] if mixed else []) +
                            (["--overlap-after-prefill"] if after_prefill else []))
    environment = dict(os.environ)
    if trace_phases:
        environment["QVAC_GRID_SCHEDULER_TRACE"] = "1"
    replay = subprocess.run(command, text=True, capture_output=True, env=environment)
    if replay.returncode:
        print(replay.stderr, file=sys.stderr)
        return replay.returncode
    native = replay.stdout
    if native.startswith("QVAC_GRID_TEST_SKIPPED"):
        print(native.strip())
        return 0
    native = json.loads(native)
    if trace_phases:
        environment.pop("QVAC_GRID_SCHEDULER_TRACE", None)
        control = subprocess.run(command, text=True, capture_output=True, env=environment)
        assert control.returncode == 0, control.stderr
        assert json.loads(control.stdout) == native, "tracing changed scheduler results"
        assert "scheduler_batch " not in control.stderr, "disabled trace emitted phases"
        phases = []
        for line in replay.stderr.splitlines():
            if line.startswith("scheduler_batch "):
                match = re.match(r"scheduler_batch phase=(\w+) epoch=(\d+) time_ns=(\d+)", line)
                assert match, line
                phase, epoch, timestamp = match.groups()
                phases.append((phase, int(epoch), int(timestamp)))
        assert phases, "missing scheduler phase trace"
        assert [p[2] for p in phases] == sorted(p[2] for p in phases), phases
        for begin, end in [("forward_begin", "forward_end"),
                           ("prefill_collect_begin", "prefill_collect_end")]:
            starts = {epoch: i for i, (phase, epoch, _) in enumerate(phases) if phase == begin}
            ends = {epoch: i for i, (phase, epoch, _) in enumerate(phases) if phase == end}
            assert starts and starts.keys() == ends.keys(), (begin, starts, ends)
            assert all(starts[epoch] < ends[epoch] for epoch in starts), phases
        if consecutive:
            collections = [(epoch, i) for i, (phase, epoch, _) in enumerate(phases)
                           if phase == "prefill_collect_begin"]
            assert len(collections) == 3, collections
            for epoch, index in collections:
                assert any(phase == "forward_end" and following > epoch
                           for phase, following, _ in phases[:index]), phases

    environ = show(root, "python/sglang/srt/environ.py")
    match = re.search(r"SGLANG_DISABLE_OVERLAP_AFTER_PREFILL\s*=\s*EnvBool(?:WithAlias)?\(\s*(True|False)",
                      environ)
    if match is None:
        raise ValueError("upstream prefill overlap default is missing")
    disable_after_prefill = match.group(1) == "True" or after_prefill
    flag = lambda value: SimpleNamespace(get=lambda: value)  # noqa: E731
    envs = SimpleNamespace(SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=flag(disable_after_prefill))

    namespace = {"deque": deque, "envs": envs, "Deque": object, "Tuple": object,
                 "Union": object, "Optional": object,
                 "CheckPhase": SimpleNamespace(BUSY=object())}
    module = methods(show(root, SCHEDULER), {"event_loop_normal", "event_loop_overlap",
                                             "should_process_last_batch_early"})
    exec(compile(ast.fix_missing_locations(module), SCHEDULER, "exec"), namespace)

    class Mode:
        def __init__(self, name):
            self.name = name

        def is_extend(self):
            return self.name == "extend"

        def is_decode(self):
            return self.name == "decode"

    class Batch:
        def __init__(self, entry):
            self.id = entry["id"]
            self.forward_mode = Mode(entry["mode"])
            self.is_extend_in_batch = self.forward_mode.is_extend()
            self.spec_algorithm = SimpleNamespace(is_none=lambda: not speculative_prefill)

        def grammar_needs_sync(self):
            return False

        def copy(self):
            return self

    script = [Batch(entry) if entry else None for entry in native["script"]]
    trace = []

    class Upstream:
        event_loop_normal = namespace["event_loop_normal"]
        event_loop_overlap = namespace["event_loop_overlap"]
        should_process_last_batch_early = namespace["should_process_last_batch_early"]

        def __init__(self):
            self.gracefully_exit = False
            self._engine_paused = False
            self.pause_state = SimpleNamespace(paused=False)
            self.invariant_checker = SimpleNamespace(run=lambda *args: None)
            self.require_mlp_sync = False
            self.enable_unified_memory = False
            self.is_generation = True
            self.running_batch = None
            self.last_batch = None
            self.iteration = 0

        def increment_scheduler_iterations(self):
            pass

        def ingest_requests(self):
            pass

        def get_next_batch_to_run(self, running_batch, last_batch):
            batch = script[self.iteration] if self.iteration < len(script) else None
            self.iteration += 1
            return SimpleNamespace(running_batch=running_batch, batch_to_run=batch)

        def run_batch(self, batch):
            trace.append(f"L{batch.id}")
            return batch.id

        def _apply_war_barrier(self):
            pass

        def process_batch_result(self, batch, result):
            trace.append(f"P{batch.id}")

        def on_idle(self):
            if self.iteration >= len(script):
                self.gracefully_exit = True

        def launch_batch_sample_if_needed(self, result, batch):
            pass

    upstream = Upstream()
    if normal:
        upstream.event_loop_normal()
    else:
        upstream.event_loop_overlap()
    passed = trace == native["trace"]
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(
            {"pin": PIN, "script": native["script"], "native": native["trace"],
             "upstream": trace, "passed": passed}, indent=1) + "\n")
    print("upstream", " ".join(trace))
    print("native  ", " ".join(native["trace"]))
    if not passed:
        print("FAIL: SchedulerLoop's launch/result order differs from event_loop_overlap")
        return 1
    print(f"PASS: {len(script)} epochs, {len(trace)} events identical")
    return 0


if __name__ == "__main__":
    sys.exit(main())
