"""Upstream's unchanged HostKVCache index methods and group transactions, on CPU.

Inject finished pool geometry only; no payload, pinning or DMA is simulated.
"""
from __future__ import annotations

import abc
import ast
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import threading

SOURCES = {
    "memory_pool_host.py": "f0e7aa5085a89b092d2c3c52102a75f2190284548552cf36df13efb5b3eede30",
    "pool_host/base.py": "16e107882176dc97d892e80a0048177993cb4ac260b396887c74d35fd4b94812",
    "pool_host/group.py": "b2d9c56f592ad2662e5b0532e7631679814ca3779d4874bd422e5be2f3a0f147",
    "hicache_storage.py": "ad8d92aa8bd6a8352293b77b4bce63b79d0d06889cb90024677c32e644b7a8ad",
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
    if not root or not all((Path(root) / "python/sglang/srt/mem_cache" / s).is_file() for s in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU torch required")
        return 77
    ns = dict(torch=torch, abc=abc, threading=threading, wraps=wraps,
              dataclass=dataclass, Enum=Enum, contextmanager=contextmanager)
    selections = {
        "hicache_storage.py": {"PoolName", "host_pool_name", "PoolHitPolicy", "PoolTransfer", "merge_source_transfers"},
        "pool_host/base.py": {"synchronized", "HostKVCache", "uses_shared_host_layout", "shared_host_layout_domains"},
        "memory_pool_host.py": {"LogicalHostPool"},
        "pool_host/group.py": {"PoolEntry", "HostPoolGroup"},
    }
    for source, names in selections.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == SOURCES[source], source
        nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in names
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), source, "exec"), ns)
    cls = ns["HostKVCache"]
    # Construct the abstract class's finished index state. Payload methods are
    # never called, and every ledger/group method below is the unchanged
    # reference source.
    cls.__abstractmethods__ = frozenset()
    ops, expected = [], []
    coverage = Counter()
    group, pools, held, transfers, reclaims = None, {}, {}, [], []

    def tensor(x):
        return None if x is None else torch.tensor(x, dtype=torch.int64)

    def value(x):
        return x.tolist() if isinstance(x, torch.Tensor) else x

    def run(op):
        nonlocal group, pools, held, transfers, reclaims
        ops.append(op)
        reclaims = []
        result = None
        try:
            kind = op["op"]
            if kind == "init":
                pools, held, transfers = {}, {}, []
                entries = []
                for p in op["pools"]:
                    if p.get("logical"):
                        pool = ns["LogicalHostPool"](p["size"], p["page"])
                        coverage["logical_pool"] += 1
                    else:
                        pool = cls.__new__(cls)
                        pool.size, pool.page_size, pool.dcp_size = p["size"], p["page"], p["dcp"]
                        pool.layout, pool.device, pool.can_use_write_back_jit = "layer_first", "cpu", False
                        pool.lock = threading.RLock()
                        pool.clear()
                    name, mode = p["name"], p["reclaim"]
                    pools[name] = pool

                    def reclaim(n, name=name, mode=mode):
                        reclaims.append(f"{name}:{n}")
                        if mode == "throw":
                            raise RuntimeError("reclaim")
                        if held.get(name) is not None:
                            group.free(held[name], pool=name)
                            held[name] = None

                    entries.append(ns["PoolEntry"](name, pool, None, lambda x: x,
                                   is_primary_index_anchor=p["anchor"],
                                   host_evict_fn=None if mode == "none" else reclaim))
                group = ns["HostPoolGroup"](entries)
            elif kind == "alloc":
                result = group.alloc(op["n"], pool=op["pool"])
                held[op["id"]] = result
            elif kind == "free":
                result = group.free(tensor(op["indices"]), pool=op["pool"])
            elif kind == "clear":
                group.clear()
            elif kind == "resolve":
                transfers = [ns["PoolTransfer"](t["name"], tensor(t["host"]), tensor(t["device"]),
                             indices_from_pool=t["from"]) for t in op["transfers"]]
                result = group.resolve_host_transfers(transfers,
                    primary_device_indices=tensor(op["primary_device"]),
                    primary_host_indices=tensor(op["primary_host"])) is not None
                coverage["resolve_success" if result else "resolve_miss"] += 1
                coverage["derived"] += sum(t.indices_from_pool is not None for t in transfers)
            elif kind == "release":
                result = group.release_transfers(transfers)
            else:
                raise AssertionError(kind)
        except (AssertionError, ValueError, IndexError, RuntimeError, KeyError):
            result = "error"
            coverage["errors"] += 1
        coverage[op["op"]] += 1
        coverage["reclaims"] += len(reclaims)
        expected.append(dict(result=value(result), available=[p.available_size() for p in pools.values()],
            transfers=[[value(t.host_indices), value(t.device_indices)] for t in transfers], reclaims=reclaims))
        return value(result)

    def init(page=1, dcp=1, modes=("none", "none", "none")):
        run(dict(op="init", pools=[dict(name=n, size=8 * page, page=page, dcp=dcp,
                 anchor=n == "full", reclaim=m) for n, m in zip(["full", "mamba", "swa"], modes)]))

    def transfer(name, device=None, host=None, source=None):
        return dict(name=name, host=host, device=device, **{"from": source})

    def resolve(ts, primary_device=None, primary_host=None):
        return run(dict(op="resolve", transfers=ts, primary_device=primary_device, primary_host=primary_host))

    rng = random.Random(999)
    for page in (1, 2, 4):
        for dcp in (1, 2, 4):
            init(page, dcp)
            unit = page * dcp
            chunks = {n: [] for n in pools}
            for _ in range(600):
                name = rng.choice(list(pools))
                if chunks[name] and rng.random() < .4:
                    chunk = chunks[name].pop(rng.randrange(len(chunks[name])))
                    run(dict(op="free", pool=name, indices=chunk))
                else:
                    x = run(dict(op="alloc", pool=name, n=rng.randrange(10) * unit, id="last"))
                    if x is not None:
                        chunks[name].append(x)
            run(dict(op="clear"))
            x = run(dict(op="alloc", pool="full", n=unit, id="last"))
            run(dict(op="free", pool="full", indices=x))
            run(dict(op="free", pool="full", indices=x))  # Double-free rejection
            if unit > 1:
                run(dict(op="alloc", pool="full", n=1, id="bad"))

    for _ in range(1200):
        modes = tuple(rng.choice(["none", "free", "throw"]) for _ in range(3))
        init(modes=modes)
        for name in pools:
            run(dict(op="alloc", pool=name, n=rng.randrange(9), id=name))
        ts = [transfer("swa", list(range(rng.randrange(11)))),
              transfer("mamba", list(range(rng.randrange(11))))]
        if rng.random() < .5:
            ts.append(transfer("mamba", list(range(rng.randrange(5)))))
        if rng.random() < .5:
            ts.append(transfer("unknown", [0, 1]))
        ts.append(transfer("z-derived", source=rng.choice(["full", "mamba", "missing"])))
        rng.shuffle(ts)
        ok = resolve(ts, [9, 8], [1, 2])
        if ok is True:
            run(dict(op="release"))
        # Next allocation proves rollback/release FIFO ordering, not just size.
        for name in pools:
            run(dict(op="alloc", pool=name, n=2, id="last"))

    # Existing, empty, incomplete, derived and repeated-fragment transfers.
    init()
    pre = run(dict(op="alloc", pool="mamba", n=2, id="pre"))
    assert resolve([transfer("mamba", [7, 8], pre), transfer("swa", None),
                    transfer("derived", source="mamba")]) is True
    run(dict(op="release"))
    resolve([])
    resolve([transfer("swa", []), transfer("mamba", []), transfer("derived", source="swa")])
    run(dict(op="release"))
    # The compressed FULL anchor owns no payload or DCP widening. SWA has
    # an independent ledger; compressed KV/state side entries borrow FULL/SWA.
    for page in (1, 2, 4, 16, 64):
        for capacity in (0, 1, 8):
            run(dict(op="init", pools=[
                dict(name="full", size=capacity * page, page=page, dcp=4,
                     logical=True, anchor=True, reclaim="none"),
                dict(name="swa", size=8 * page, page=page, dcp=1,
                     anchor=False, reclaim="none")]))
            chunks = []
            for _ in range(300):
                if chunks and rng.random() < .45:
                    chunk = chunks.pop(rng.randrange(len(chunks)))
                    run(dict(op="free", pool="full", indices=chunk))
                else:
                    x = run(dict(op="alloc", pool="full", n=rng.randrange(10) * page, id="last"))
                    if x is not None:
                        chunks.append(x)
            run(dict(op="clear"))
            if page > 1:
                run(dict(op="alloc", pool="full", n=1, id="bad"))
                run(dict(op="free", pool="full", indices=[0]))
            run(dict(op="free", pool="full", indices=[]))
            primary = run(dict(op="alloc", pool="full", n=min(capacity, 2) * page, id="primary"))
            assert resolve([transfer("swa", list(range(page))),
                            transfer("compressed", source="full"),
                            transfer("state", source="swa")], list(range(len(primary))), primary) is True
            run(dict(op="release"))
            run(dict(op="free", pool="full", indices=primary))
            # Independent SWA failure must not consume FULL anchor capacity.
            assert resolve([transfer("swa", list(range(9 * page))),
                            transfer("compressed", source="full")], [], []) is False
            run(dict(op="alloc", pool="full", n=capacity * page, id="all"))
            run(dict(op="clear"))
    replay = subprocess.run([sys.argv[1]], input="".join(json.dumps(op) + "\n" for op in ops),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in replay.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), replay.stderr)
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (i, ops[i], a, e)
    for key in ("resolve_success", "resolve_miss", "errors", "derived", "reclaims", "release", "logical_pool"):
        assert coverage[key] > 0, (key, coverage)
    print(json.dumps(dict(operations=len(actual), coverage=coverage), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
