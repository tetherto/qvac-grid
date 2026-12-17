"""Upstream constructor/capacity/preflight differential with ordinary CPU allocations.

Runs unchanged HostKVCache and MambaPoolHost constructors and payload methods.
MHA/MLA transfer views are not initialized; base construction is exercised.
Index pages use the reference constructor, inheriting finished root capacity.
PP MIN and allocator policy are explicit fixture inputs; no collective or real
RAM/hugetlb discovery is qualified here.
"""
from __future__ import annotations

import abc
import ast
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from functools import wraps
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import NamedTuple

from host_payload_differential import SOURCES

ASSEMBLER = "hybrid_cache/hybrid_pool_assembler.py"
ASSEMBLER_SHA = "3d10be7d86197e678224f7a28dcd0232b332218e839d78261ac8abf5baab62c7"


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python runtime missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not all((Path(root) / "python/sglang/srt/mem_cache" / s).is_file()
                           for s in (*SOURCES, ASSEMBLER)):
        print("QVAC_GRID_TEST_SKIPPED: T sources required")
        return 77
    try:
        import torch
        import numpy as np
        import msgspec
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: T Torch/numpy/msgspec required")
        return 77
    torch.set_num_threads(1)
    logger = logging.getLogger("construction")
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    ns = dict(torch=torch, np=np, msgspec=msgspec, abc=abc, threading=threading,
              wraps=wraps, Enum=Enum, _is_xpu=False, _is_cuda=False, _is_hip=False, _is_npu=False,
              HiSparseHostPoolMixin=type("HiSparseHostPoolMixin", (), {}),
              make_kernel_ptr_table=lambda *args, **kwargs: None,
              current_platform=SimpleNamespace(capabilities=SimpleNamespace(hicache_device_kernels=False)),
              logger=logger, _npu_hicache_mamba_io_mode=lambda: "sync",
              get_allocator_from_storage=lambda _: None,
              contextmanager=contextmanager, NamedTuple=NamedTuple,
              _host_memory_budget=ContextVar("budget", default=None),
              HUGEPAGE_MODE_OFF="off", HUGEPAGE_MODE_PREFER="prefer", HUGEPAGE_MODE_REQUIRED="required")
    selections = {
        "pool_host/base.py": {"HostKVCache", "synchronized", "host_memory_budget_scope",
                              "HostMemoryPreflight", "host_memory_preflight",
                              "_host_memory_allocation_bytes", "host_memory_budget_from_plain_hugetlb"},
        "pool_host/page_unified.py": {"PageUnifiedLayout"},
        "device_pool_info.py": {"MambaStateBufferInfo", "IndexKeyBufferInfo", "IndexKeyLayout"},
        "pool_host/mha.py": {"MHATokenToKVPoolHost"},
        "pool_host/mamba.py": {"MambaPoolHost"},
        "pool_host/mla.py": {"MLATokenToKVPoolHost"},
        "pool_host/dsa.py": {"DSAIndexerPoolHost"},
        ASSEMBLER: {"_split_hicache_size"},
    }
    for source, names in selections.items():
        raw = (Path(root) / "python/sglang/srt/mem_cache" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == (ASSEMBLER_SHA if source == ASSEMBLER else SOURCES[source])
        nodes = [n for n in ast.parse(raw).body if getattr(n, "name", None) in names
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), source, "exec"), ns)

    def reference(op):
        if op["kind"] == "split":
            pools = tuple(SimpleNamespace(host_capacity_bytes=n) for n in op["sizes"])
            return list(ns["_split_hicache_size"](op["gb"], pools))
        allocations, sync = [], []

        def allocate(dims, *, dtype, **_):
            t = torch.empty(dims, dtype=dtype)
            allocations.append(t.nbytes)
            if len(allocations) == op["fail_at"]:
                raise RuntimeError("injected allocation failure")
            return t

        def sync_fixed(n, _):
            sync.append(n)
            return min(n, op["sync"]) if op["sync"] >= 0 else n

        ns["ALLOC_MEMORY_FUNCS"] = {"cpu": allocate}
        ns["sync_fixed_hicache_size"] = sync_fixed
        ns["_hugetlb_page_size_and_mode"] = lambda *_: (0 if op["mode"] == "off" else 64, op["mode"])
        result = dict(failed=False, size=0, row=0, mappings=[], allocations=allocations, sync=sync)
        with ns["host_memory_budget_scope"](tuple(op["budget"])):
            try:
                if op["kind"] == "mamba":
                    def info(count, width):
                        return ns["MambaStateBufferInfo"](
                            temporal=torch.empty((count, op["device"], 0 if op["empty"] else 6), dtype=torch.float32),
                            conv=(torch.empty((count, op["device"], 3), dtype=torch.float16),
                                  torch.empty((count, op["device"], 5), dtype=torch.float16)),
                            extra_checkpoint_buffers=(torch.empty((op["device"], width), dtype=torch.int64),)
                            if op["side"] else ())
                    pool = ns["MambaPoolHost"](info(op["layers"], 3), op["ratio"], op["gb"],
                        device_capacity=op["device"], pin_memory=False, layout=op["layout"],
                        mtp_draft_buffer_infos=tuple(info(1, d + 2) for d in range(op["drafts"])))
                elif op["kind"] == "index":
                    descriptor = ns["IndexKeyBufferInfo"](
                        page_size=op["page"], compress_ratio=1,
                        key_layout=list(ns["IndexKeyLayout"])[0],
                        buffers=tuple(torch.empty((3, op["page"] * 132), dtype=torch.uint8)
                                      for _ in range(op["layers"] + op["drafts"])))
                    pool = ns["DSAIndexerPoolHost"](descriptor,
                        layer_mapping={i: i for i in range(op["layers"] + op["drafts"])},
                        target_device_layer_num=op["layers"], num_host_pages=op["pages"],
                        transfer_page_size=op["page"], layout=op["layout"],
                        buffer_device="cpu", dtype=torch.bfloat16, pin_memory=False, dcp_size=op["dcp"])
                else:
                    cls = ns["MLATokenToKVPoolHost" if op["kind"] == "mla" else "MHATokenToKVPoolHost"]
                    pool = cls.__new__(cls)
                    pool.layer_num, pool.target_layer_num = op["layers"] + op["drafts"], op["layers"]
                    pool.head_num, pool.head_dim, pool.v_head_dim = 2, 8, 8
                    pool.dtype = torch.float16
                    pool.head_group_num, pool.page_unified_layout = 1, None
                    pool.kv_cache_dim, pool._native_buffers = 16, None
                    pool._size_per_token = pool.layer_num * 16 * pool.dtype.itemsize
                    pool._transfer_device = torch.device("cpu")
                    ns["HostKVCache"].__init__(pool, dtype=pool.dtype,
                        device_capacity_tokens=op["device"], size_per_token=pool.get_size_per_token(),
                        start_layer=0, end_layer=op["layers"], host_to_device_ratio=op["ratio"],
                        host_size=op["gb"], page_size=op["page"], layout=op["layout"],
                        pin_memory=False, device="cpu", host_token_capacity=op["explicit"],
                        dcp_size=op.get("dcp", 1))
                result.update(size=pool.logical_size, row=pool.get_size_per_token(), mappings=pool.get_mapping_lengths())
            except (ValueError, RuntimeError, AssertionError):
                result["failed"] = True
            result["budget"] = list(ns["_host_memory_budget"].get())
        return result

    rng = random.Random(999)
    cases = []
    for kind in ("mha", "mamba"):
        for _ in range(700):
            page = rng.choice([1, 2, 4, 8]) if kind == "mha" else 1
            explicit = rng.choice([None, page * 3, page * 7]) if kind == "mha" else None
            if kind == "mha" and rng.randrange(12) == 0:
                explicit = -1 if page == 1 else page + 1
            op = dict(kind=kind, layers=rng.choice([1, 3, 7]), drafts=rng.choice([0, 1, 2]),
                device=rng.choice([5, 16, 32]), ratio=rng.choice([0., .2, 1., 1.2, 2., 2.5]),
                gb=rng.choice([0., 0., .000001, .000004, .000016, .0001]),
                sync=rng.choice([-1, -1, 0, 7, 31]), page=page, explicit=explicit,
                layout=rng.choice(["page_first", "page_first_direct"] if kind == "mamba" else
                                  ["layer_first", "page_first", "page_first_direct", "page_head", "page_unified"]),
                mode=rng.choice(["off", "prefer", "required"]),
                budget=[rng.choice([-1, 0, 500, 10000, 1000000]), rng.choice([0, 512, 10000, 1000000])],
                empty=rng.choice([False, True]), side=rng.choice([False, True]),
                fail_at=rng.choice([-1, -1, -1, 1, 3]))
            cases.append(op)
    # Fixed decimal-GB boundaries where Python // differs from floor(a/b).
    # MLA DCP pages arrive widened; index pages inherit finished physical
    # capacity. Sizing/sync inputs deliberately vary for index but are ignored.
    for kind in ("mla", "index"):
        for _ in range(700):
            op = dict(rng.choice(cases[:700]), kind=kind, dcp=rng.choice([1, 2, 4]),
                      pages=rng.choice([1, 3, 8]),
                      layout=rng.choice(["layer_first", "page_first", "page_first_direct"] +
                                        (["page_unified"] if kind == "mla" else [])))
            if kind == "mla":
                op["page"] *= op["dcp"]
            cases.append(op)
    for kind in ("mha", "mamba"):
        cases.append(dict(cases[0], kind=kind, layout="invalid", explicit=None,
                          budget=[1000000, 0], mode="off", fail_at=-1))
    cases.append(dict(cases[0], explicit=0))
    for base in [1e-6, 1e-5, .0001]:
        for gb in [math.nextafter(base, 0), base, math.nextafter(base, math.inf)]:
            cases.append(dict(cases[0], gb=gb, explicit=None, budget=[1000000, 0], mode="off", fail_at=-1))
    for _ in range(100):
        cases.append(dict(kind="split", gb=rng.choice([0., 1., 3., 16., 128.]),
                          sizes=[rng.randrange(1, 1 << 40) for _ in range(rng.randrange(1, 6))]))
    expected = [reference(c) for c in cases]
    replay = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                            text=True, capture_output=True, check=True)
    actual = [json.loads(s) for s in replay.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected), replay.stderr)
    coverage = Counter()
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, (i, cases[i], a, e)
        coverage[cases[i]["kind"]] += 1
        if isinstance(e, dict):
            coverage["failed" if e["failed"] else "allocated"] += 1
            coverage["pp_sync"] += bool(e["sync"])
    print(json.dumps(dict(cases=len(cases), coverage=coverage), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
