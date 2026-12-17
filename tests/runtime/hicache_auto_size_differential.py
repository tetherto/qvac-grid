"""Upstream's unchanged auto_size_hicache/byte estimators/scoped budget vs C++.

Descriptors, sampled headroom and world MIN are controlled fixture inputs.
No CUDA/PP serving or actual allocation is claimed by this CPU comparison.
"""
from __future__ import annotations

import ast
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace as NS
from typing import NamedTuple

FILES = {
    "hicache_auto_size.py": "18538de7cce96605a728c2cb9b2cb66436155f7355b08fda3c676c86e3577559",
    "pool_host/base.py": "16e107882176dc97d892e80a0048177993cb4ac260b396887c74d35fd4b94812",
}


class Pool:
    def __init__(self, spec):
        if spec["bytes"] % 2:
            self.host_capacity_bytes = spec["bytes"]
        else:
            self.get_kv_size_bytes = lambda: (spec["bytes"] // 2, spec["bytes"] // 2)
        self.views = [Pool(v) for v in spec["views"]]
        self.layer_router = NS(
            sub_pools=lambda: [NS(name=i) for i in range(len(self.views))] if self.views else [NS(name=0)],
            view=lambda i: self.views[i] if self.views else self,
            sub_pool=lambda _: None)
        self.device = "cpu"


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or any(not (Path(root) / "python/sglang/srt/mem_cache" / f).is_file() for f in FILES):
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    current, state = {}, {}
    budget = ContextVar("budget", default=None)
    memory = NS()

    def available(*, allow_cgroup_fallback):
        assert not allow_cgroup_fallback
        state["samples"] += 1
        return current["snapshot"][0]

    class Allocator:
        @staticmethod
        def free_hugetlb_bytes():
            return current["snapshot"][1]

    def tensor(values, **_):
        return Box(values[0])

    class Box:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    def all_reduce(value, **_):
        state["collectives"] += 1
        state["reduce_input"] = value.value
        value.value = min(value.value, current["reduce"])

    def override(_, **kw):
        memory.hicache_ratio = kw["hicache_ratio"]

    ns = dict(contextmanager=contextmanager, NamedTuple=NamedTuple,
              _host_memory_budget=budget, HICACHE_HOST_MEMORY_RESERVE_BYTES=10 * 1024**3,
              HUGEPAGE_MODE_OFF="off", HUGEPAGE_MODE_PREFER="prefer", HUGEPAGE_MODE_REQUIRED="required",
              available_host_memory_bytes=available, ranks_per_host=lambda: current["snapshot"][2],
              _hugetlb_page_size_and_mode=lambda *_: tuple(current["policy"]),
              get_allocator_type=lambda: "default", get_allocator_class_from_storage=lambda _: Allocator,
              get_memory=lambda: memory, get_context=lambda: NS(override=override),
              get_parallel=lambda: NS(world_group=NS(cpu_group="world")),
              _ALLOCATION_SLACK_FRACTION=.05, _SIZEABLE_POOLS=(Pool,),
              DeepSeekV4TokenToKVPool=type("OtherPool", (), {}),
              IdSpaceKind=NS(SLIDING_WINDOW="swa"), logger=logging.getLogger("hicache-test"),
              torch=NS(float64="double", tensor=tensor, distributed=NS(
                  is_initialized=lambda: current["reduce"] is not None,
                  all_reduce=all_reduce, ReduceOp=NS(MIN="min"))))
    names = {"host_memory_budget_scope", "_host_memory_allocation_bytes", "host_memory_budget_plain_hugetlb",
             "host_memory_budget_from_plain_hugetlb", "HostMemoryPreflight", "host_memory_preflight",
             "_sub_pool_views", "_pool_bytes", "_leaf_bytes", "_draft_bytes", "_estimate_hicache_bytes", "auto_size_hicache"}
    for f, digest in FILES.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache" / f).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, f
        nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in names
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), f, "exec"), ns)
    estimate = ns["_estimate_hicache_bytes"]

    def counted_estimate(*args):
        state["estimates"] += 1
        state["bytes"] = estimate(*args)
        return state["bytes"]

    ns["_estimate_hicache_bytes"] = counted_estimate
    rng = random.Random(9996)
    operations, expected, coverage = [], [], Counter()

    def view(depth=0):
        return dict(bytes=rng.randrange(1, 2**34), views=[view(depth + 1) for _ in range(rng.randrange(1, 4))]
                    if depth < 2 and rng.random() < .3 else [])

    for i in range(1600):
        mode = ["off", "prefer", "required"][i % 3]
        op = dict(kind="size", kv=view(), recurrent=rng.randrange(2**31) if i % 2 else 0,
                  drafts=[dict(pool=view(), target=1000, capacity=rng.randrange(1, 1000)) for _ in range(i % 4)],
                  enabled=i % 11 != 0, fraction=None if i % 13 == 0 else rng.choice([.2, .5, .8, 1.]),
                  ratio=rng.choice([1.2, 2., 4.]), policy=[0 if mode == "off" else 2**21, mode],
                  snapshot=[rng.randrange(2**40), rng.randrange(2**40), rng.choice([1, 2, 3, 8, 16])],
                  reduce=None if i % 2 else rng.choice([.125, .5, 1.5, 2.]),
                  book=[rng.randrange(2**30) for _ in range(i % 4)])
        if i % 17 == 0:
            op["snapshot"][:2] = [1, 0]  # no headroom: collective still precedes rejection
        if i % 19 == 0:
            op["snapshot"][:2] = [1, 2**38]  # negative plain budget with usable hugetlb
        for j, draft in enumerate(op["drafts"]):
            if (i + j) % 2:
                draft["target"] = 2048  # SWA sidecars follow target SWA capacity
        current = op
        state = dict(bytes=-1, estimates=0, samples=0, collectives=0, reduce_input=-1)
        memory.hicache_ratio, memory.hicache_host_memory_fraction = op["ratio"], op["fraction"]
        target = Pool(op["kv"])
        target.size = 1000
        target.swa_kv_pool = NS(size=2048)
        drafts = [Pool(d["pool"]) for d in op["drafts"]]
        for j, (pool, d) in enumerate(zip(drafts, op["drafts"])):
            pool.size = d["capacity"]
            if d["target"] == 2048:
                drafts[j] = NS(layer_router=NS(sub_pool=lambda _: "swa"), swa_kv_pool=pool)
        # Exercise both packed/default plans and explicit sidecar draft plans.
        sidecar = i % 3 == 0
        params = NS(token_to_kv_pool_allocator=NS(get_kvcache=lambda: target,
                    state=NS(pool=Pool(dict(bytes=op["recurrent"], views=[])))),
                    req_to_token_pool=NS(holds_state_slots=bool(op["recurrent"])),
                    mtp_draft_device_pools=[] if sidecar else drafts)
        plan = NS(mode="sidecar", device_pools=drafts) if sidecar else None
        result = dict(failed=False, inside=None, flight=None)
        with ns["host_memory_budget_scope"]((123, 456)):
            try:
                with ns["auto_size_hicache"](params, plan, enabled=op["enabled"]):
                    result["inside"] = list(budget.get())
                    result["flight"] = list(ns["host_memory_preflight"](op["book"], Allocator, "cpu"))
            except (ValueError, ZeroDivisionError):
                result["failed"] = True
            result["after"] = list(budget.get())
        result.update(state, ratio=memory.hicache_ratio)
        operations.append(op)
        expected.append(result)
        coverage[mode] += 1
        coverage["refused" if result["failed"] else "entered"] += 1
        coverage["active" if state["samples"] else "bypass"] += 1
    replay = subprocess.run([sys.argv[1]], input="".join(json.dumps(op) + "\n" for op in operations),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in replay.stdout.splitlines()]
    assert len(actual) == len(expected), replay.stderr
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (i, operations[i], a, e)
    print(json.dumps(dict(cases=len(actual), coverage=coverage), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
