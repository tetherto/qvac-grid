"""CPU-tier event polling against unchanged upstream; transport inputs are explicit."""
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS


def main():
    source = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    path = Path(source or ".") / "python/sglang/srt/mem_cache/unified_radix_cache.py"
    if not source or not path.is_file():
        print("QVAC_GRID_TEST_SKIPPED: T sources missing")
        return 77
    try:
        import torch
    except ImportError:
        print("QVAC_GRID_TEST_SKIPPED: PyTorch missing")
        return 77
    raw = path.read_bytes()
    digest = "058ca25cbda6909464cb1491bb4053f575444815e3bb28cc8940134afdebe8c3"
    assert hashlib.sha256(raw).hexdigest() == digest
    wanted = {
        "_count_ready_acks", "_sync_hicache_ready_counts", "_hicache_sync_digest",
        "check_hicache_events", "flush_pending_backups", "writing_check",
        "loading_check", "_log_write_ack_metrics", "has_free_load_back_slot",
        "is_load_back_event_done",
    }
    node = next(n for n in ast.parse(raw).body
                if isinstance(n, ast.ClassDef) and n.name == "UnifiedRadixCache")
    node.bases = []
    node.body = [n for n in node.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    assert len(node.body) == len(wanted)
    ns = dict(torch=torch)
    module = ast.Module(ast.parse("from __future__ import annotations").body + [node], [])
    exec(compile(ast.fix_missing_locations(module), "target-hicache-events", "exec"), ns)

    class Event:
        def __init__(self, ready=False):
            self.ready, self.queries, self.waits = ready, 0, 0

        def query(self):
            self.queries += 1
            return self.ready

        def synchronize(self):
            self.waits += 1
            self.ready = True

    expected = []
    for mode, pp, wm, lm, peer, divergence in itertools.product(range(3), (0, 1), range(8), range(8), range(4), (0, 1)):
        cache = ns["UnifiedRadixCache"]()
        counts = NS(reduces=0, rounds=0, flushes=0)

        def reduce(values, op):
            assert op == torch.distributed.ReduceOp.MIN
            assert values.numel() == (4 if mode == 0 else 1 if mode == 1 else 3)
            counts.reduces += 1
            flat = values.reshape(-1)
            for i in range(2 if mode == 0 else 1):
                flat[i] = peer if pp else min(int(flat[i]), peer)
            if divergence and mode != 1:
                flat[-1] = -1

        def bound():
            counts.rounds += 1

        def flush():
            counts.flushes += 1

        events = [Event(bool((wm if i < 3 else lm) & (1 << (i % 3)))) for i in range(6)]
        cc = NS(ack_write_queue=[NS(finish_event=e, node_ids=[]) for e in events[:3]],
                ack_load_queue=[NS(finish_event=e, node_ids=[]) for e in events[3:]],
                start_writing=flush, layer_done_counter=NS(num_counters=3, events=[NS(finish_event=Event())]))
        cache.cache_controller = cc
        cache.linker = cache.buffer_pipeline = cache.metrics_collector = None
        cache.enable_storage = cache.enable_storage_metrics = False
        cache.pp_rank, cache.pp_size = pp, 2 if pp else 1
        cache.host_memory_mode = "cache"
        cache.tree_core = NS(write_back_duplicate_reclaim_digest=0)
        cache._all_reduce = reduce
        cache._bound_async_work = bound
        cache._shm_count_exchange = lambda: None
        failed = False
        try:
            (cache.check_hicache_events if mode == 0 else
             cache.writing_check if mode == 1 else cache.loading_check)()
        except AssertionError:
            failed = True
        expected.append([mode, pp, wm, lm, peer, divergence, int(failed),
                         len(cc.ack_write_queue), len(cc.ack_load_queue),
                         *(v for e in events for v in (e.queries, e.waits)),
                         counts.reduces, counts.rounds, counts.flushes,
                         int(cache.has_free_load_back_slot()),
                         int(cache.is_load_back_event_done(-1)),
                         int(cache.is_load_back_event_done(0))])
    result = subprocess.run([sys.argv[1], "--events"], text=True, capture_output=True, check=True)
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for a, e in zip(actual, expected):
        assert a == e, dict(native=a, target=e)
    print(json.dumps(dict(scenarios=len(actual), exact=True, source_sha256=digest)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
