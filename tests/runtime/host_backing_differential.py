"""Replay upstream's actual host backing ledger/compaction methods on CPU byte buffers.

The constructor's RAM sizing, pinned allocation and CUDA registration are not
part of this slice. Inject their finished byte region/geometry, then execute
the source-hashed reference methods without replacing any allocation logic.
"""
from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Callable, Sequence
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading

SOURCE = "python/sglang/srt/mem_cache/kv/memory/host_backing.py"
SHA256 = "d5c0345fec2e5b1b33cb85559a44cc837bff867218491997fe78043d0f56d456"


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not (Path(root) / SOURCE).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T source and Python runtime required")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU torch required for T reference")
        return 77
    raw = (Path(root) / SOURCE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "T host backing source mismatch"
    nodes = [n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef)
             or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    namespace = dict(torch=torch, threading=threading, math=math, Callable=Callable,
                     Sequence=Sequence, contextmanager=contextmanager, _is_cuda=False, _is_hip=False)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), namespace)
    cls = namespace["_SharedPageEnvelopeHostBacking"]
    coverage = Counter()
    total = 0

    for seed in range(12):
        rng = random.Random(seed)
        geometries = [(1, 8), (4, 16), (2, 12)]
        psize, pbytes = geometries[seed % 3]
        pools = [dict(name="full", page_size=psize, page_bytes=pbytes, down=seed % 4 == 0)]
        if seed % 4 >= 2:
            pools.append(dict(name="aux", page_size=1 if seed % 2 else 4, page_bytes=24, down=True))
        config = dict(capacity=192, pools=pools)
        b = cls.__new__(cls)
        b.sides = {p["name"]: cls._Side(page_size=p["page_size"], page_bytes=p["page_bytes"],
                   page_num=192 // p["page_bytes"], grow_direction="down" if p["down"] else "up") for p in pools}
        b.capacity_bytes = b._allocatable_bytes = 192
        b.raw = torch.zeros(192, dtype=torch.uint8)
        b.pin_memory = False
        b.lock = threading.RLock()
        b._layout_condition = threading.Condition(b.lock)
        b._layout_users = 0
        b._layout_lease_state = cls._LayoutLeaseState()
        b._compacting = b._destroyed = False
        b._pending_transfer_events = {}
        b._users = set()
        b._peer_write_gate = None
        quiescent = True
        b.set_peer_write_gate(lambda: quiescent)
        ops, expected = [], []

        def state(result):
            return dict(result=result, free=b.free_bytes(),
                        available=[b.available_size(p["name"]) for p in pools],
                        mapping=[[s.logical_to_physical.get(j // s.page_size, -1) * s.page_size + j % s.page_size
                                  if j // s.page_size in s.logical_to_physical else -1
                                  for j in range(s.page_num * s.page_size)] for s in b.sides.values()],
                        raw=b.raw.tolist())

        def run(op):
            nonlocal quiescent
            ops.append(op)
            kind = op["op"]
            before = {name: dict(s.logical_to_physical) for name, s in b.sides.items()}
            try:
                if kind == "alloc":
                    value = b.alloc_many(op["requests"])
                    result = None if value is None else [x.tolist() for x in value]
                    coverage["allocation_miss" if value is None else "allocation_hit"] += 1
                elif kind == "free":
                    result = b.free(op["name"], torch.tensor(op["indices"], dtype=torch.int64))
                elif kind == "clear":
                    result = b.clear(op["name"])
                elif kind == "gate":
                    quiescent = op["value"]
                    result = None
                elif kind == "fit":
                    result = b.can_fit_many_then(op["requests"], op["following"], empty=op["empty"])
                elif kind == "write":
                    s = b.sides[op["name"]]
                    with b.layout_lease():
                        ids = b.translate_indices(op["name"], torch.tensor(op["indices"], dtype=torch.int64))
                        for index in ids[::s.page_size].tolist():
                            start = index // s.page_size * s.page_bytes
                            b.raw[start:start+s.page_bytes].fill_(op["value"])
                    result = None
                else:
                    raise AssertionError(kind)
            except (AssertionError, ValueError, KeyError):
                result = "error"
                coverage["rejection"] += 1
            coverage[kind] += 1
            if any(physical != b.sides[name].logical_to_physical.get(logical, physical)
                   for name, mapping in before.items() for logical, physical in mapping.items()):
                coverage["compaction"] += 1
            expected.append(state(result))
            return result

        for step in range(1500):
            name = rng.choice(list(b.sides))
            s = b.sides[name]
            roll = rng.random()
            if roll < .46:
                requests = []
                for _ in range(rng.randint(1, 3)):
                    side_name = rng.choice(list(b.sides))
                    requests.append([side_name, rng.randint(0, 8) * b.sides[side_name].page_size])
                result = run(dict(op="alloc", requests=requests))
                if isinstance(result, list):
                    for (side_name, _), indices in zip(requests, result):
                        run(dict(op="write", name=side_name, indices=indices, value=(step % 254) + 1))
            elif roll < .70 and s.logical_to_physical:
                pages = rng.sample(list(s.logical_to_physical), rng.randint(1, min(4, len(s.logical_to_physical))))
                indices = [p*s.page_size+i for p in pages for i in range(s.page_size)]
                if rng.random() < .1:
                    indices += indices[:s.page_size]  # invalid duplicate free must be atomic
                run(dict(op="free", name=name, indices=indices))
            elif roll < .79:
                run(dict(op="gate", value=rng.choice([True, False])))
            elif roll < .83:
                run(dict(op="clear", name=name))
            else:
                run(dict(op="fit", requests=[[name, rng.randint(0, 12)*s.page_size]],
                         following=[[name, rng.randint(0, 12)*s.page_size]], empty=rng.choice([True, False])))
        result = subprocess.run([sys.argv[1]], input="\n".join(json.dumps(op) for op in [config, *ops])+"\n",
                                text=True, capture_output=True, check=True)
        actual = [json.loads(line) for line in result.stdout.splitlines()]
        assert len(actual) == len(expected), (seed, len(actual), len(expected))
        for i, (a, e) in enumerate(zip(actual, expected)):
            assert a == e, (seed, i, ops[i], {k: (a[k], e[k]) for k in e if a[k] != e[k]})
        total += len(ops)
    for key in ("compaction", "rejection", "allocation_miss", "write", "clear", "gate", "fit"):
        assert coverage[key] > 0, key
    print(json.dumps(dict(status="pass", operations=total, seeds=12, coverage=coverage, source_sha256=SHA256)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
