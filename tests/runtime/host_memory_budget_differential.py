"""Execute upstream's unchanged scoped host-budget helpers, with sampled inputs.

No RAM allocation, CUDA import, cgroup discovery or allocator policy is
substituted into the algorithm: those dependencies supply controlled inputs.
This qualifies accounting only, not platform discovery or real mappings.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from typing import NamedTuple

SOURCE = "python/sglang/srt/mem_cache/pool_host/base.py"
SHA256 = "16e107882176dc97d892e80a0048177993cb4ac260b396887c74d35fd4b94812"
RESERVE = 10 * 1024**3


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not (Path(root) / SOURCE).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    raw = (Path(root) / SOURCE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA256, "T pool host source mismatch"
    names = {"host_memory_budget_scope", "_host_memory_allocation_bytes",
             "host_memory_budget_plain_hugetlb", "host_memory_budget_from_plain_hugetlb",
             "HostMemoryPreflight", "host_memory_preflight"}
    nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in names
             or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    current = {}
    sampled = 0

    def available_host_memory_bytes(*, allow_cgroup_fallback):
        nonlocal sampled
        assert allow_cgroup_fallback == (not current["auto_size"])
        sampled += 1
        return current["snapshot"][0]

    class Allocator:
        def free_hugetlb_bytes(self):
            return current["snapshot"][1]

    ns = dict(contextmanager=contextmanager, NamedTuple=NamedTuple,
              _host_memory_budget=ContextVar("budget", default=None),
              HICACHE_HOST_MEMORY_RESERVE_BYTES=RESERVE,
              HUGEPAGE_MODE_OFF="off", HUGEPAGE_MODE_PREFER="prefer", HUGEPAGE_MODE_REQUIRED="required",
              available_host_memory_bytes=available_host_memory_bytes,
              ranks_per_host=lambda: current["snapshot"][2],
              _hugetlb_page_size_and_mode=lambda *_: tuple(current["policy"]))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), SOURCE, "exec"), ns)
    operations, expected, stack = [], [], []
    coverage = Counter()

    def run(op):
        nonlocal current, sampled
        current, sampled = op, 0
        operations.append(op)
        result = None
        before = ns["_host_memory_budget"].get()
        kind = op["op"]
        if kind == "push":
            scope = ns["host_memory_budget_scope"](tuple(op["budget"]))
            scope.__enter__()
            stack.append(scope)
        elif kind == "pop":
            stack.pop().__exit__(None, None, None)
        else:
            result = list(ns["host_memory_preflight"](
                op["lengths"], Allocator(), "cpu", auto_size=op["auto_size"], book=op["book"]))
            coverage["scoped" if before is not None else "unscoped"] += 1
            coverage[op["policy"][1]] += 1
            coverage["probe" if not op["book"] else "book"] += 1
            coverage["rejected" if result[0] > result[1] else "admitted"] += 1
            after = ns["_host_memory_budget"].get()
            if before and before[1] > 0 and after and after[1] == 0 and after[0] < before[0]:
                coverage["plain_fallback_drains_pool"] += 1
        b = ns["_host_memory_budget"].get()
        expected.append(dict(result=result, budget=list(b) if b is not None else None, samples=sampled))

    def flight(lengths, policy, snapshot=(RESERVE + 100, 64, 1), book=True, auto_size=False):
        run(dict(op="preflight", lengths=lengths, policy=policy, snapshot=snapshot,
                 book=book, auto_size=auto_size))

    # Batch rounding, fallback drain, failed/non-booking admissions, nesting,
    # empty batches and negative plain headroom must preserve the reference
    # helpers' distinctions.
    for plain in [-11, -1, 0, 7, 32, 100]:
        for huge in [0, 7, 16, 31, 32, 65]:
            for mode in ["off", "prefer", "required"]:
                policy = [0 if mode == "off" else 8, mode]
                run(dict(op="push", budget=[plain, huge]))
                for lengths in [[], [0], [9, 9], [1, 17], [32], [65], [1]]:
                    flight(lengths, policy, book=False)
                    flight(lengths, policy)
                run(dict(op="push", budget=[100, 100]))
                flight([9], policy)
                run(dict(op="pop"))
                flight([1], policy)
                run(dict(op="pop"))
                for ranks in [1, 2, 3, 8, 16]:
                    flight([9, 9], policy, (RESERVE + plain, huge, ranks), auto_size=True)
                    flight([], policy, (RESERVE + plain, huge, ranks))

    rng = random.Random(999)
    for _ in range(4000):
        if len(stack) < 4 and rng.random() < .15:
            run(dict(op="push", budget=[rng.randrange(-200, 10000), rng.randrange(10000)]))
        elif stack and rng.random() < .15:
            run(dict(op="pop"))
        else:
            mode = rng.choice(["off", "prefer", "required"])
            page = 0 if mode == "off" else rng.choice([8, 4096, 2**21, 2**30])
            flight([rng.randrange(2**22) for _ in range(rng.randrange(5))], [page, mode],
                   (rng.randrange(RESERVE * 4), rng.randrange(2**32), rng.choice([1, 2, 3, 4, 8, 16])),
                   book=rng.choice([True, False]), auto_size=rng.choice([True, False]))
    while stack:
        run(dict(op="pop"))
    replay = subprocess.run([sys.argv[1]], input="".join(json.dumps(op) + "\n" for op in operations),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in replay.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), replay.stderr)
    for index, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (index, operations[index], a, e)
    for key in ["scoped", "unscoped", "off", "prefer", "required", "probe", "book",
                "rejected", "admitted", "plain_fallback_drains_pool"]:
        assert coverage[key] > 0, (key, coverage)
    print(json.dumps(dict(operations=len(actual), coverage=coverage), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
