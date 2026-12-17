"""Execute upstream's unchanged registration/rollback methods against a runtime transcript.

These tests need no CUDA device and make no claim about physical registration.
The actual mmap/register/DMA path is exercised by host_allocator_cuda.
"""
import ast
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace


def main():
    root = os.environ.get("QVAC_GRID_TEST_UPSTREAM_SOURCE")
    source = Path(root or ".") / "python/sglang/srt/mem_cache/pool_host/common.py"
    if not root or not source.is_file():
        print("QVAC_GRID_TEST_SKIPPED: T source required")
        return 77
    raw = source.read_bytes()
    expected_sha = "0a893ca9dff46c889640cb71f393146f3919c47ab8c4ab5cf5163c2620a0bb0a"
    assert hashlib.sha256(raw).hexdigest() == expected_sha
    selected = {"_cuda_host_register", "_cuda_host_unregister", "_cuda_host_unregister_ranges"}
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                           *[f for f in ast.parse(raw).body if isinstance(f, ast.FunctionDef) and f.name in selected]], type_ignores=[])
    code = compile(ast.fix_missing_locations(tree), str(source), "exec")

    def reference(c):
        calls = []
        failures = dict(c["unregister_failures"])
        counter = 0

        def register(p, n, flags):
            nonlocal counter
            assert flags == 0
            calls.append(["register", p, n])
            counter += 1
            return int(counter - 1 == c["fail_register"])

        def unregister(p):
            calls.append(["unregister", p])
            if failures.get(p, 0):
                failures[p] -= 1
                return 1
            return 0

        runtime = SimpleNamespace(cudaHostRegister=register, cudaHostUnregister=unregister,
                                  cudaGetErrorString=lambda _: "injected error")
        logger = logging.getLogger("registration-test")
        logger.disabled = True
        ns = dict(math=math, torch=SimpleNamespace(cuda=SimpleNamespace(cudart=lambda: runtime)),
                  envs=SimpleNamespace(SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB=SimpleNamespace(get=lambda: c["limit"])),
                  hugepage_size_requested=lambda: c["hugepage"], tensor_uses_hugepage=lambda _: c["hugepage"] > 0,
                  _CUDA_HOST_REGISTERED_RANGES_ATTR="ranges", logger=logger,
                  _mlock_host_buffer=lambda _: None, _munlock_host_buffer=lambda _: None)
        exec(code, ns)
        buffer = SimpleNamespace(data_ptr=lambda: c["base"], numel=lambda: c["bytes"], element_size=lambda: 1)
        error = False
        try:
            ns["_cuda_host_register"](buffer, c["granularity"])
        except (ValueError, RuntimeError):
            error = True
        # No registration attribute after preflight failure or successful rollback.
        # The allocation owner has no registrations to destroy in that case.
        if not hasattr(buffer, "ranges"):
            buffer.ranges = []
        snapshots = [list(buffer.ranges)]
        for _ in range(3):
            ns["_cuda_host_unregister"](buffer)
            snapshots.append(list(buffer.ranges))
        return dict(error=error, snapshots=snapshots, calls=calls)

    rng = random.Random(20261118)
    cases = []
    gib = 1 << 30
    for _ in range(1500):
        c = dict(base=1 << 40, bytes=rng.choice([0, 1, 4095, gib - 1, gib, 3 * gib + 4097, 19 * gib]),
                 granularity=rng.choice([None, 0, -1, 4096, 3 * 4096, 3 * gib, 4097]),
                 hugepage=rng.choice([0, 2 << 20, gib]), limit=rng.choice([-1, 1, 2, 4, 256]),
                 fail_register=rng.choice([-1, 0, 1, 2]), unregister_failures=[])
        clean = reference(c)
        pointers = [event[1] for event in clean["calls"] if event[0] == "register"]
        c["unregister_failures"] = [[p, rng.randrange(4)] for p in pointers]
        cases.append(c)
    run = subprocess.run([sys.argv[1]], input="".join(json.dumps(c) + "\n" for c in cases),
                         text=True, capture_output=True, timeout=60)
    assert run.returncode == 0, run.stderr
    actual = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(actual) == len(cases)
    for c, got in zip(cases, actual):
        want = json.loads(json.dumps(reference(c)))
        assert got == want, (c, got, want)
    print(json.dumps(dict(cases=len(cases), exact=True, source_sha256=expected_sha)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
