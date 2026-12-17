#!/usr/bin/env python3
"""Compare production request row allocation/generations with exact upstream."""
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace
from typing import List, Optional
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

PIN = SGLANG_COMMIT


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not Path(root).is_dir():
        print("QVAC_GRID_TEST_SKIPPED: set QVAC_GRID_TEST_UPSTREAM_SOURCE")
        return 0
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU PyTorch required")
        return 0
    revision = subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"], text=True).strip()
    assert revision == PIN, revision
    relative = "python/sglang/srt/mem_cache/memory_pool.py"
    raw = subprocess.check_output(["git", "-C", root, "show", f"{PIN}:{relative}"])
    assert (Path(root) / relative).read_bytes() == raw, "modified upstream source"
    tree = ast.parse(raw)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ReqToTokenPool")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ("alloc_rows", "free_rows", "clear")]
    ns = dict(torch=torch, Optional=Optional, List=List)
    exec(compile(ast.Module(body=methods, type_ignores=[]), relative, "exec"), ns)
    wire, expected = [], []
    for size in (1, 4, 17):
        rng = random.Random(7405 + size)
        pool = SimpleNamespace(_alloc_size=size + 1, req_generation=torch.zeros(size + 1, dtype=torch.int64),
                               _aux_cache=None, _on_alloc_rows=None)
        live = set()
        scripted = [("N", size), ("A", size), ("C",), ("A", size), ("A", 1),
                    ("F", list(range(1, size + 1))), ("A", size), ("C",), ("A", 0)]
        for i in range(1000):
            if i < len(scripted):
                op = scripted[i]
            elif rng.randrange(12) == 0:
                op = ("C",)
            elif live and rng.randrange(2):
                op = ("F", rng.sample(sorted(live), rng.randrange(1, len(live) + 1)))
            else:
                op = ("A", rng.randrange(size + 2))
            allocated = []
            if op[0] in ("N", "C"):
                ns["clear"](pool)
                live.clear()
                wire.append("N " + str(size) if op[0] == "N" else "C")
            elif op[0] == "A":
                allocated = ns["alloc_rows"](pool, op[1])
                if allocated is not None:
                    live.update(allocated)
                wire.append(f"A {op[1]}")
            else:
                ns["free_rows"](pool, op[1])
                live.difference_update(op[1])
                wire.append("F " + str(len(op[1])) + " " + " ".join(map(str, op[1])))
            expected.append(dict(allocated=allocated, available=len(pool.free_slots),
                                 generations=pool.req_generation.tolist()))
    result = subprocess.run([sys.argv[1]], input="\n".join(wire) + "\n", capture_output=True,
                            text=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected)
    for i, (native, upstream) in enumerate(zip(actual, expected)):
        assert native == upstream, (i, wire[i], native, upstream)
    summary = dict(upstream=PIN, source_sha256=hashlib.sha256(raw).hexdigest(),
                   torch=torch.__version__, operations=len(wire), exact=True)
    if len(sys.argv) > 2:
        import gzip
        out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        with gzip.open(out / "traces.json.gz", "wt") as stream:
            json.dump(dict(operations=wire, native=actual, upstream=expected), stream)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
