"""Run upstream's unchanged L2 engine with real CUDA events, streams and pinned copies.

Pool callbacks are identical row-copy fixtures, not serving kernel bindings.
The oracle tests orchestration, translation and completion, not throughput.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from functools import cache
import hashlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any, Callable, NamedTuple, Optional

SOURCES = {
    "mem_cache/l2_transfer.py": "1576f382c3158501854ce6f844164dea997651a75eb5882bd6cebe64d26ba18b",
    "managers/cache_controller.py": "187dd4f6cd74a7fa9f236e27269fe90fe95c504e4ed433653df58d2a175ceacd",
}


def main():
    venv = os.environ.get("QVAC_GRID_TEST_UPSTREAM_VENV")
    python = str(Path(venv, "bin/python")) if venv else None
    if python and not Path(python).is_file():
        print("QVAC_GRID_TEST_SKIPPED: upstream venv missing")
        return 77
    if venv and Path(sys.prefix).resolve() != Path(venv).resolve():
        os.execv(python, [python, *sys.argv])
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    if not root or not all((Path(root) / "python/sglang/srt" / p).is_file() for p in SOURCES):
        print("QVAC_GRID_TEST_SKIPPED: upstream source missing")
        return 77
    try:
        import torch
    except ImportError:
        return 77
    if not torch.cuda.is_available():
        print("QVAC_GRID_TEST_SKIPPED: CUDA device missing")
        return 77
    ns = dict(torch=torch, Any=Any, Callable=Callable, NamedTuple=NamedTuple,
              Optional=Optional, contextmanager=contextmanager, cache=cache,
              logger=logging.getLogger(__name__), device_module=torch.cuda,
              shared_host_layout_domains=lambda pools: [],
              envs=SimpleNamespace(
                  SGLANG_ENABLE_MLP_SYNC_METADATA_FILL=SimpleNamespace(get=lambda: True),
                  SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES=SimpleNamespace(get=lambda: 0)))
    for source, digest in SOURCES.items():
        raw = (Path(root) / "python/sglang/srt" / source).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, source
        nodes = [n for n in ast.parse(raw).body
                 if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and
                     (source.endswith("l2_transfer.py") or n.name in {"LayerLoadingEvent", "LayerDoneCounter"}))
                 or isinstance(n, ast.ImportFrom) and n.module == "__future__"]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), source, "exec"), ns)

    class Pool:
        def __init__(self, layers, width, offset, dcp, log, name):
            self.layer_num, self.dcp_size, self.log, self.name = layers, dcp, log, name
            self.device = torch.device("cuda", 0)
            self.host = torch.full((layers, 12, width), -1, dtype=torch.float32, pin_memory=True)
            self.data = (torch.arange(layers * 12 * width, dtype=torch.float32) + offset).reshape(layers, 12, width).cuda()

        def prepare_transfer_indices(self, host, device, backend):
            h, d = host.cpu(), device.cpu()
            show = lambda values: ",".join(str(v) for v in values.tolist())
            self.log.append(f"{self.name}:prepare:{show(h)}:{show(d)}")
            return h, d // self.dcp_size

        def backup_from_device_all_layer_physical(self, pool, host, device, backend):
            self.log.append(f"{self.name}:backup")
            for h, d in zip(host.tolist(), device.tolist()):
                for layer in range(self.layer_num):
                    self.host[layer, h].copy_(self.data[layer, d], non_blocking=True)

        def load_to_device_per_layer_physical(self, pool, host, device, layer, backend, *, is_draft):
            self.log.append(f"{self.name}:load:{layer}:{int(is_draft)}")
            for h, d in zip(host.tolist(), device.tolist()):
                self.data[layer, d].copy_(self.host[layer, h], non_blocking=True)

    def reference(case):
        layers, width, dcp = (case[k] for k in ("layers", "width", "dcp"))
        log = []
        pools = [Pool(layers, width, 100, dcp, log, "kv"),
                 Pool(1, width + 1, 1000, dcp, log, "side"),
                 Pool(1, width + 2, 2000, dcp, log, "draft")]
        engine = ns["L2TransferEngine"](case["backend"])
        hi = torch.tensor([4, 1, 6, 3], dtype=torch.int64)
        di = torch.tensor([0, 4 * dcp + dcp - 1, 2 * dcp, 6 * dcp + dcp - 1], dtype=torch.int64)
        transfers = [ns["L2Transfer"](p, p, hi, di, device_translate=lambda ids: 11 - ids) for p in pools]
        completion = engine.submit_device_to_host(transfers)
        completion.finish_event.synchronize()
        assert completion.timing_enabled
        for p in pools:
            p.data.fill_(-2)
        counter = ns["LayerDoneCounter"](layers)
        events = counter.events[counter.update_producer()]
        events.start_event.record()
        transfers[-1] = transfers[-1]._replace(
            layer_mapper=lambda layer: 0 if layer == layers - 1 else None, is_draft=True)

        def done(layer):
            log.append(f"done:{layer}")
            events.complete(layer)

        def submit():
            return engine.submit_host_to_device(transfers, transfer_layer_id_max=layers,
                                                start_event=events.start_event, on_layer_done=done)
        if case["current"]:
            with engine.on_current_stream():
                with engine.on_current_stream():
                    completion = submit()
        else:
            completion = submit()
        counter.set_consumer(0)
        counter.wait_until(layers - 1)
        torch.cuda.current_stream().synchronize()
        completion.finish_event.synchronize()
        values = lambda t: t.cpu().to(torch.int64).flatten().tolist()
        return dict(host=values(pools[0].host), device=values(pools[0].data),
                    side=values(pools[1].data), draft=values(pools[2].data), trace=log)

    cases = [dict(layers=l, width=w, dcp=d, backend=b, current=c)
             for l, w, d, b, c in itertools.product((1, 2, 5), (1, 7, 16), (1, 2, 4),
                                                     ("direct", "kernel"), (False, True))]
    expected = [reference(case) for case in cases]
    result = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                            text=True, capture_output=True, timeout=180)
    if result.returncode == 77:
        return 77
    assert result.returncode == 0, result.stderr
    actual = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(actual) == len(expected), (len(actual), len(expected))
    for case, native, upstream in zip(cases, actual, expected):
        assert native == upstream, (case, native, upstream)
    print(json.dumps(dict(cases=len(cases), exact=True, cuda=True, sources=SOURCES)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
