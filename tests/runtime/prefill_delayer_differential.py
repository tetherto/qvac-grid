#!/usr/bin/env python3
"""CPU differential of the prefill delayer's negotiation against SGLang's code.

Pass the native replay executable, optionally an output directory. Set
QVAC_GRID_TEST_UPSTREAM_SOURCE to a reference checkout containing the tested
commit. Executes the reference classes directly from that git tree.
"""
from __future__ import annotations

import ast
import builtins
import dataclasses
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import NamedTuple, Optional
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT
PATH = "python/sglang/srt/managers/prefill_delayer.py"
REASONS = {"": 0, "no_wait": 1, "wait_success": 2, "wait_timeout": 3, "token_watermark": 4, "delay": 5}
ESTIMATIONS = {"all": 0, "none": 1, "mixed": 2}


class Scalar:
    def __init__(self, value):
        self.value = value

    def item(self):
        return self.value


class Column(list):
    def min(self):
        return Scalar(builtins.min(self))

    def max(self):
        return Scalar(builtins.max(self))

    def sum(self):
        return Scalar(builtins.sum(self))


class Gathered:
    """The [rank, field] tensor the reference reads by column."""

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, key):
        return Column(row[key[1]] for row in self.rows)


def reference_classes(source: bytes) -> dict:
    tree = ast.parse(source)
    wanted = ("_State", "_NegotiateOutput", "PrefillDelayer")
    body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in wanted]
    namespace = {"dataclasses": dataclasses, "dataclass": dataclasses.dataclass,
                 "field": dataclasses.field, "time": time, "NamedTuple": NamedTuple,
                 "Optional": Optional}
    exec(compile(ast.Module(body=body, type_ignores=[]), PATH, "exec"), namespace)
    return namespace


def cases(count: int):
    rng = random.Random(20261212)
    for _ in range(count):
        ranks = rng.choice((1, 2, 2, 3, 8))
        config = dict(
            max_delay_passes=rng.choice((1, 2, 3, 30)),
            watermark=rng.choice((None, None, 0.5)),
            ratio=rng.choice((None, None, 0.25, 0.5, 1.0)),
            max_delay_ms=500.0,
            prefill_max_requests=rng.choice((None, None, 1, 4)),
            num_dp_ranks=rng.choice((1, ranks, 8)),
            attn_dp=rng.choice((0, 1)),
            skip_first=rng.choice((0, 0, 1)),
        )
        previous = rng.choice((None, None, (rng.choice((1, 2, 28, 29)), rng.choice((0.0, 1e7)))))
        local = dict(
            prefillable=rng.choice((0, 1)), token_usage=rng.choice((0.2, 0.8)),
            running=rng.choice((0, 1, 4, 8, 15, 20)), max_prefill_bs=rng.choice((0, 1, 4, 10)),
            max_running=rng.choice((1, 8, 20, 128)), waiting=rng.choice((0, 1, 2, 7)),
        )
        mode = rng.choice(("all", "none", "mixed", "random"))
        rows = []
        for rank in range(ranks):
            prefillable = {"all": 1, "none": 0, "mixed": int(rank == 0) if ranks > 1 else 1,
                           "random": rng.choice((0, 1))}[mode]
            rows.append([prefillable, rng.choice((0, 0, 0, 1)), rng.choice((0, 1, 4, 8, 15, 20)),
                         rng.choice((0, 1, 4, 10)), rng.choice((0, 1, 2, 7)), rng.choice((0, 0, 1))])
        yield config, previous, local, rows


def main() -> int:
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    reference = reference_classes(
        subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{PATH}"]))
    delayer_class, state_class = reference["PrefillDelayer"], reference["_State"]
    inputs, expected = [], []
    for config, previous, local, rows in cases(6000):
        delayer = delayer_class.__new__(delayer_class)
        delayer.__dict__.update(
            _max_delay_passes=config["max_delay_passes"],
            _token_usage_low_watermark=config["watermark"],
            _queue_min_ratio=config["ratio"],
            _max_delay_ms=config["max_delay_ms"],
            _queue_trigger_enabled=config["ratio"] is not None,
            _prefill_max_requests=config["prefill_max_requests"],
            attn_dp_enabled=bool(config["attn_dp"]),
            num_dp_ranks=config["num_dp_ranks"],
            skip_first_delayer=bool(config["skip_first"]),
        )
        sent = {}

        def gather(**kwargs):
            sent.update(kwargs)
            return Gathered(rows)

        delayer._gather_info = gather
        state = None
        if previous:
            state = state_class(delayed_count=previous[0],
                                start_time=time.perf_counter() - previous[1] / 1000.0)
        out = delayer._negotiate_should_allow_prefill_pure(
            prev_state=state, local_prefillable=bool(local["prefillable"]),
            token_usage=local["token_usage"], running_batch=local["running"],
            max_prefill_bs=local["max_prefill_bs"], max_running_requests=local["max_running"],
            waiting_queue_len=local["waiting"])
        expected.append(" ".join(str(int(value)) for value in (
            out.output_allow, REASONS[out.output_reason], ESTIMATIONS[out.input_estimation],
            out.next_state.delayed_count if out.next_state else -1, out.num_prefillable,
            out.num_token_watermark_force_allow, out.wait_forward_passes,
            sent["local_prefillable"], sent["local_token_watermark_force_allow"],
            sent["running_batch"], sent["max_prefill_bs"], sent["waiting_queue_len"],
            sent["queue_timeout_expired"])))
        unset = lambda value: -1 if value is None else value  # noqa: E731
        inputs.append(" ".join(str(value) for value in (
            config["max_delay_passes"], unset(config["watermark"]), unset(config["ratio"]),
            config["max_delay_ms"], unset(config["prefill_max_requests"]), config["num_dp_ranks"],
            config["attn_dp"], config["skip_first"], int(previous is not None),
            previous[0] if previous else 0, previous[1] if previous else 0,
            local["prefillable"], local["token_usage"], local["running"], local["max_prefill_bs"],
            local["max_running"], local["waiting"], len(rows),
            *(value for row in rows for value in row))) + "\n")
    output = subprocess.check_output([sys.argv[1]], input="".join(inputs), text=True)
    actual = output.splitlines()
    if len(sys.argv) > 2:
        evidence = Path(sys.argv[2])
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "cases.txt").write_text("".join(inputs))
        (evidence / "native.txt").write_text(output)
        (evidence / "upstream.txt").write_text("\n".join(expected) + "\n")
    if actual != expected:
        for case, native, upstream in zip(inputs, actual, expected):
            if native != upstream:
                print(f"FAIL {case.strip()}: native={native} upstream={upstream}")
        return 1
    print(f"{len(actual)}/{len(expected)} negotiations match upstream {PIN}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
