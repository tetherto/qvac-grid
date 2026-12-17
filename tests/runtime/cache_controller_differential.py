"""Run SGLang's unchanged batching/event-counter methods against the native replay.

Real CPU Torch index tensors; device events are transcript-only test doubles.
This checks scheduling contracts, never GPU copies or CUDA ordering.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

SOURCES = {
    "managers/cache_controller.py": "187dd4f6cd74a7fa9f236e27269fe90fe95c504e4ed433653df58d2a175ceacd",
    "mem_cache/hicache_storage.py": "ad8d92aa8bd6a8352293b77b4bce63b79d0d06889cb90024677c32e644b7a8ad",
}


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python runtime missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not all((Path(root) / "python/sglang/srt" / s).is_file() for s in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU torch required")
        return 77

    log, events = [], []

    class Event:
        def __init__(self):
            self.id, self.ready = len(events), True
            events.append(self)

        def record(self):
            log.append(f"record:{self.id}")
            self.ready = False

        def query(self):
            log.append(f"query:{self.id}")
            return self.ready

        def synchronize(self):
            raise AssertionError("unexpected CPU synchronization")

    def wait_event(event):
        log.append(f"wait:{event.id}")

    ns = dict(torch=torch, dataclass=dataclass, Enum=Enum,
              device_module=SimpleNamespace(Event=Event,
                  current_stream=lambda: SimpleNamespace(wait_event=wait_event)))
    selections = {
        "mem_cache/hicache_storage.py": {"PoolName", "host_pool_name", "PoolHitPolicy", "PoolTransfer", "merge_source_transfers"},
        "managers/cache_controller.py": {"CacheOperation", "LayerLoadingEvent", "LayerDoneCounter"},
    }
    for source, names in selections.items():
        raw = (Path(root) / "python/sglang/srt" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCES[source], source
        nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in names
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), source, "exec"), ns)
    policies = list(ns["PoolHitPolicy"])
    cls = ns["CacheOperation"]
    counter, operations, commands, expected = None, {}, [], []
    coverage = Counter()

    def tensor(v):
        return None if v is None else torch.tensor(v, dtype=torch.int64)

    def transfer(v):
        return ns["PoolTransfer"](name=v["name"], host_indices=tensor(v["host"]),
            device_indices=tensor(v["device"]), indices_from_pool=v["from"],
            keys=v["keys"], hit_policy=policies[v["policy"]])

    def indices(v):
        return None if v is None else v.tolist()

    def transfer_value(t):
        return dict(name=t.name, host=indices(t.host_indices), device=indices(t.device_indices),
                    keys=t.keys, policy=policies.index(t.hit_policy), **{"from": t.indices_from_pool})

    def operation_value(op):
        return dict(id=op.id, priority=op.priority, nodes=op.node_ids,
                    host=indices(op.host_indices), device=indices(op.device_indices),
                    transfers=None if op.pool_transfers is None else [transfer_value(t) for t in op.pool_transfers])

    def run(cmd):
        nonlocal counter
        commands.append(cmd)
        kind, result = cmd["op"], None
        coverage[kind] += 1
        log.clear()
        try:
            if kind == "make":
                op = cls(tensor(cmd["host"]), tensor(cmd["device"]), cmd["node"], cmd["priority"],
                         None if cmd["transfers"] is None else [transfer(t) for t in cmd["transfers"]])
                operations[cmd["name"]] = op
                result = operation_value(op)
            elif kind == "merge":
                ops = [operations[name] for name in cmd["names"]]
                op = cls.merge_ops(ops)
                if len(ops) == 1:
                    assert op is ops[0]
                    coverage["singleton_identity"] += 1
                operations[cmd["name"]] = op
                result = operation_value(op)
            elif kind == "source":
                t = ns["merge_source_transfers"]([transfer(t) for t in cmd["transfers"]], cmd["name"])
                result = None if t is None else transfer_value(t)
            elif kind == "init":
                events.clear()
                counter = ns["LayerDoneCounter"](cmd["layers"])
            elif kind == "producer":
                result = counter.update_producer()
            elif kind == "consumer":
                counter.set_consumer(cmd["index"])
            elif kind == "complete":
                counter.events[cmd["index"]].complete(cmd["layer"])
            elif kind == "start":
                counter.events[cmd["index"]].start_event.record()
            elif kind == "wait":
                counter.wait_until(cmd["layer"])
            elif kind == "reset":
                counter.reset()
            elif kind == "ready":
                events[cmd["event"]].ready = cmd["value"]
            else:
                raise AssertionError(kind)
        except (AssertionError, IndexError, ValueError):
            result = "error"
            coverage[f"{kind}_errors"] += 1
        expected.append(dict(result=result,
            producer=-1 if counter is None else counter.producer_index,
            consumer=-1 if counter is None else counter.consumer_index, log=list(log)))

    # Fixed edge cases: null differs from empty, pool groups preserve first
    # occurrence order, and source merging differs from operation merging.
    for seed in range(12):
        rng = random.Random(seed)

        def random_indices(optional=False):
            return None if optional and rng.randrange(4) == 0 else [rng.randrange(512) for _ in range(rng.randrange(9))]

        def random_transfers():
            return [dict(name=rng.choice(["kv", "swa", "mamba", "side", "window_3"]),
                         host=random_indices(True), device=random_indices(True),
                         keys=rng.choice([None, [], [f"key{rng.randrange(8)}", "tail"]]),
                         policy=rng.randrange(3),
                         **{"from": rng.choice([None, None, "kv", "swa", "window_3"])})
                    for _ in range(rng.randrange(9))]

        for group in range(60):
            names = []
            for i in range(rng.randrange(1, 7)):
                name = f"op{i}"
                names.append(name)
                n = rng.randrange(12)
                run(dict(op="make", name=name, host=list(range(n)), device=[rng.randrange(512) for _ in range(n)],
                         node=rng.randrange(-1, 100), priority=rng.choice([None, -20, 0, 4, 10000]),
                         transfers=rng.choice([None, [], random_transfers()])))
            run(dict(op="merge", name="merged", names=names))
            run(dict(op="merge", name="nested", names=["merged", names[0], "merged"]))
            run(dict(op="merge", name="single", names=["nested"]))
            transfers = random_transfers()
            run(dict(op="source", name=rng.choice(["swa", "mamba", "side"]), transfers=transfers))
        run(dict(op="merge", name="empty", names=[]))

        for layers in (1, 2, 7, 32):
            run(dict(op="init", layers=layers))
            run(dict(op="wait", layer=layers))  # no consumer: unconditional no-op
            # Deterministic wraparound and failed reuse before randomized work.
            for index in range(3):
                run(dict(op="producer"))
                run(dict(op="start", index=index))
                run(dict(op="complete", index=index, layer=layers-1))
            run(dict(op="producer"))
            run(dict(op="reset"))
            run(dict(op="producer"))  # reset does not reset CUDA event readiness
            for _ in range(250):
                kind = rng.choice(["producer", "consumer", "complete", "start", "wait", "ready", "reset"])
                if kind in ("producer", "reset"):
                    run(dict(op=kind))
                elif kind == "consumer":
                    run(dict(op=kind, index=rng.randrange(-1, 3)))
                elif kind == "start":
                    run(dict(op=kind, index=rng.randrange(3)))
                elif kind == "complete":
                    run(dict(op=kind, index=rng.randrange(3), layer=rng.randrange(layers + 1)))
                elif kind == "wait":
                    run(dict(op=kind, layer=rng.randrange(layers + 1)))
                else:
                    run(dict(op=kind, event=rng.randrange(len(events)), value=rng.choice([True, False])))

    completed = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in commands),
                               text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), completed.stderr)
    for i, (a, b) in enumerate(zip(actual, expected)):
        assert a == b, dict(index=i, command=commands[i], actual=a, expected=b)
    assert coverage["producer_errors"] > 100 and coverage["singleton_identity"] >= 720
    print(json.dumps(dict(result="exact", operations=len(commands), seeds=12,
                          coverage=coverage, sources=SOURCES), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
