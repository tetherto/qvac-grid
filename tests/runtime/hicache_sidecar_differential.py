"""L2 sidecar plans against hash-verified, unchanged upstream cache methods."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from enum import Enum
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: T Python missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    base = Path(root or ".") / "python/sglang/srt/mem_cache"
    sources = {
        "hicache_storage.py": "ad8d92aa8bd6a8352293b77b4bce63b79d0d06889cb90024677c32e644b7a8ad",
        "unified_radix_cache.py": "058ca25cbda6909464cb1491bb4053f575444815e3bb28cc8940134afdebe8c3",
    }
    if not root or not all((base / f).is_file() for f in sources):
        print("QVAC_GRID_TEST_SKIPPED: T sources missing")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: CPU PyTorch missing")
        return 77
    ns = dict(torch=torch, dataclass=dataclass, Enum=Enum, host_pool_name=str,
              PoolName=NS(KV="kv"), CacheTransferPhase=NS(BACKUP_HOST=0, LOAD_BACK=1, PREFETCH=2))
    for name, digest in sources.items():
        raw = (base / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, name
        nodes = []
        for node in ast.parse(raw).body:
            if getattr(node, "name", None) in {"PoolHitPolicy", "PoolTransfer", "SidecarPoolSpec", "merge_source_transfers"}:
                nodes.append(node)
            elif getattr(node, "name", None) == "UnifiedRadixCache":
                node.bases = []
                node.body = [m for m in node.body if getattr(m, "name", None) in
                             {"register_sidecar_pool", "_build_sidecar_transfers"}]
                assert len(node.body) == 2
                nodes.append(node)
        module = ast.Module(ast.parse("from __future__ import annotations").body + nodes, [])
        exec(compile(ast.fix_missing_locations(module), name, "exec"), ns)

    policies = list(ns["PoolHitPolicy"])

    def transfer(name, host, device, keys, source=None, component=1):
        return dict(name=name, host=host, device=device, keys=keys, source=source, component=component)

    def target(t):
        tensor = lambda values: None if values is None else torch.tensor(values, dtype=torch.int64)
        return ns["PoolTransfer"](name=t["name"], host_indices=tensor(t["host"]),
                                  device_indices=tensor(t["device"]), keys=t["keys"],
                                  indices_from_pool=t["source"])

    cases, expected = [], []
    # Empty/missing indices, repeated source fragments and derived lookalikes
    # exercise the distinction between component ownership and side payloads.
    for backup, kh, kd, fragments, missing, key_mode in itertools.product(
            (False, True), (None, [], [12, 13]), (None, [], [4, 5]), range(4), range(3), range(3)):
        kv = transfer("kv", kh, kd, ["root"] if key_mode else None)
        components = [transfer("swa", [20, 21] if missing != 1 else None,
                               [8, 9] if missing != 2 else [],
                               [f"key-{i}"] if key_mode == 2 or key_mode == 1 and i == 0 else None)
                      for i in range(fragments)]
        components += [transfer("swa", [22], [10], ["derived"], "kv"),
                       transfer("mamba", [30], [11], ["state"], component=2)]
        specs = [dict(name=f"payload-{i}", source=source, policy=i % 3)
                 for i, source in enumerate(("kv", "swa", "mamba", "absent", "swa"))]
        cache = ns["UnifiedRadixCache"]()
        cache.sidecar_pool_specs = []
        for spec in specs:
            cache.register_sidecar_pool(ns["SidecarPoolSpec"](
                pool_name=spec["name"], indices_from_pool=spec["source"], hit_policy=policies[spec["policy"]]))
        groups = {}
        for t in components:
            groups.setdefault(t["component"], []).append(target(t))
        result = cache._build_sidecar_transfers(0 if backup else 1, target(kv), groups)
        assert all(t.host_indices is None and t.device_indices is None and t.nodes_to_load is None for t in result)
        cases.append(dict(backup=backup, kv=kv, components=components, specs=specs))
        expected.append([[t.name, t.indices_from_pool, policies.index(t.hit_policy), t.keys] for t in result])
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                         text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(expected)
    for i, (got, want) in enumerate(zip(actual, expected)):
        assert got == want, (i, cases[i], got, want)
    print(f"HiCache sidecar plans: {len(cases)} exact T cases")
    return 0


if __name__ == "__main__":
    sys.exit(main())
