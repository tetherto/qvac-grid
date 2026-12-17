"""Request preparation/admission against unchanged upstream methods; no DMA oracle."""
import ast
import dataclasses
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

SOURCES = {
    "unified_radix_cache.py": "058ca25cbda6909464cb1491bb4053f575444815e3bb28cc8940134afdebe8c3",
    "unified_cache/components/mamba.py": "b51f7c83cd18c2a5585563867e3d5b7914b6e9fb6ac425710e5b27bd110fef91",
    "unified_cache/components/base.py": "487132870ec7784f28b486c8da05e720f8c7f5f9933709a4a37832245f516dc0",
}


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not source:
        print("QVAC_GRID_TEST_SKIPPED: T sources missing")
        return 77
    root = Path(source) / "python/sglang/srt/mem_cache"
    modules = {}
    for file, digest in SOURCES.items():
        path = root / file
        if not path.is_file():
            print("QVAC_GRID_TEST_SKIPPED: T sources missing")
            return 77
        raw = path.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, file
        modules[file] = ast.parse(raw)
    # The optional rank-consensus debug decorator is outside this single-rank
    # method oracle; the function body is compiled unchanged.
    ns = dict(dataclasses=dataclasses, logger=logging.getLogger(__name__), KVDemand=NS,
              rank_consensus=lambda **_: lambda method: method)
    declarations = ast.parse("from __future__ import annotations").body
    wanted = {
        "PrepareLoadBackResult": None,
        "MambaComponent": {"prepare_load_back", "_alloc_request_state_slot", "finalize_load_back"},
        "UnifiedRadixCache": {"init_load_back"},
    }
    for module in modules.values():
        for node in module.body:
            if isinstance(node, ast.ClassDef) and node.name in wanted:
                methods = wanted[node.name]
                if methods is not None:
                    node.bases = []
                    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in methods]
                declarations.append(node)
    exec(compile(ast.fix_missing_locations(ast.Module(declarations, [])), "target-request-hooks", "exec"), ns)

    class KV:
        mamba_pool_idx = None

        @property
        def holds_mamba(self):
            return self.mamba_pool_idx is not None

    expected = []
    for page, host_only, existing, success, retry, state_only in itertools.product(
            (1, 2, 4), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)):
        counts = NS(takes=0, frees=0)

        def take(*_):
            counts.takes += 1
            return None if retry and counts.takes == 1 else [42]

        def free(*_):
            counts.frees += 1

        storage = NS(take_state_slots=take, free_state_slots=free)
        tree = NS(component_has_host_value_only=lambda *_: True,
                  is_full_device_evicted=lambda _: not state_only)
        # The reference also takes len(indices) with restored FULL rows.
        class Indices:
            def numel(self): return 0 if state_only else 16
            def __len__(self): return self.numel()
        tree.collect_full_device_indices = lambda *_: Indices()
        comp = ns["MambaComponent"]()
        comp.tree_core, comp.component_type = tree, 2
        comp._state = lambda: (storage, None)
        comp.cache = NS(evict_for_alloc=lambda _: None)
        cache = ns["UnifiedRadixCache"]()
        cache.buffer_pipeline = cache.linker = None
        cache.tree_core, cache.ongoing_load_back = tree, {}
        cache._mamba_host_only_checkpoint = lambda: host_only

        def load(node, quota, req):
            prep = comp.prepare_load_back(node, req=req)
            comp.finalize_load_back(req, prep, success)
            if success:
                cache.ongoing_load_back[node] = True
            return success

        cache.load_back = load
        req = NS(kv=KV(), last_node=1 if state_only else 0,
                 mamba_host_hit_length=1, window_host_hit_lengths={})
        if existing: req.kv.mamba_pool_idx = 7
        params = NS(best_match_node=1, host_hit_length=0 if state_only else 16, mem_quota=None, req=req)
        length, anchor = cache.init_load_back(params)
        deferred = False
        if success and host_only:
            next_req = NS(kv=KV(), last_node=1, mamba_host_hit_length=1, window_host_hit_lengths={})
            deferred = cache.init_load_back(NS(best_match_node=1, host_hit_length=0, mem_quota=None, req=next_req)) is None
            assert not next_req.kv.holds_mamba
        expected.append([page, host_only, existing, success, retry, state_only,
                         length, int(anchor == 1), int(req.kv.holds_mamba),
                         int(existing and req.kv.mamba_pool_idx == 7), counts.takes,
                         counts.frees, int(deferred)])
    result = subprocess.run([sys.argv[1], "--request-admission"], text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for a, e in zip(actual, expected):
        assert a == e, dict(native=a, target=e)
    print(json.dumps(dict(scenarios=len(actual), exact=True, source_hashes=SOURCES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
