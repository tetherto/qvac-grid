#!/usr/bin/env python3
"""Sidecars that share a cache build each entry once.

Every rank runs its own compile sidecar and asks for the same modules. An
entry is looked up and built under its lock file, so one sidecar builds it
and the others wait and read it; prepare_cute_dsl builds a layer's missing
modules side by side, and sidecars preparing the same modules build
different ones at the same moment."""
import json
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
for name in ("triton_kernels", "deep_gemm_kernels", "extract_python_kernels"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.path.insert(0, str(root / "tools/aot"))
import triton_compile_sidecar as sidecar  # noqa: E402


def identity_of(m):
    # Three modules up to M 768; above it, one module per M.
    tactic = [64, 16] if m <= 64 else [128, 64] if m <= 256 else [256, 128] if m <= 768 else [m, m]
    return {"backend": "tgv", "tactic": tactic}


class FakeResolver:
    def resolve(self, entry, arch, multiprocessors):
        return {"ok": True, "metadata": {"selected": True},
                "identity": identity_of(entry["parameters"]["M"])}


state = threading.Lock()
compiles, running, peak = [], [0], [0]


def fake_run(command, env, capture_output, text):
    entry = json.loads(command[command.index("--entry") + 1])
    output = Path(command[command.index("--output") + 1])
    with state:
        compiles.append(entry["parameters"]["M"])
        running[0] += 1
        peak[0] = max(peak[0], running[0])
    time.sleep(0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(f".{threading.get_ident()}.partial")
    partial.write_bytes(b"library")
    partial.replace(output)
    runtime = output.parent / "runtime.so"
    runtime.write_bytes(b"runtime")
    with state:
        running[0] -= 1
    return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
        {"library": str(output), "symbols": ["__tvm_ffi_bf16_gemm"],
         "cute_dsl_runtime": str(runtime), "metadata": {"selected": True}}))


sidecar.cute_resolver = lambda sglang_root: FakeResolver()
sidecar.cute_source_fingerprints = lambda spec, sglang_root=None: {}
sidecar.cute_upstream_source_fingerprints = lambda spec, root: {}
sidecar.tool_digest = lambda *tools: "tools"
sidecar.command_version = lambda command: "c++"
sidecar.installed_versions = lambda *names: {}
sidecar.interpreter = lambda: ["python"]
sidecar.subprocess = SimpleNamespace(run=fake_run)

with tempfile.TemporaryDirectory() as scratch:
    cache = Path(scratch)
    source_root = cache / "sglang"
    (source_root / "python").mkdir(parents=True)
    (source_root / "python/kernel.py").write_text("pinned")

    def entry(m):
        return {"recipe": "sglang_bf16_gemm", "source": "python/kernel.py",
                "parameters": {"M": m, "N": 6144, "K": 4096, "bias": False}}

    def request(m):
        return sidecar.compile_cute_dsl({"entry": entry(m), "arch": 103, "multiprocessors": 148},
                                        cache, source_root, cache / "pkg")

    # Eight ranks ask for one module at the same moment. Each takes the lock
    # through its own open file, as separate sidecar processes do.
    replies = [None] * 8

    def rank(index):
        replies[index] = request(8)

    ranks = [threading.Thread(target=rank, args=(i,)) for i in range(8)]
    for thread in ranks:
        thread.start()
    for thread in ranks:
        thread.join()
    assert compiles == [8], compiles
    assert sorted(reply["cached"] for reply in replies) == [False] + [True] * 7
    assert len({reply["library"] for reply in replies}) == 1
    print("eight concurrent requests for one module built it once")

    # A layer names six entries of three modules, one of them built above:
    # the two missing modules build side by side, each once.
    compiles.clear()
    peak[0] = 0
    reply = sidecar.prepare_cute_dsl(
        {"entries": [entry(m) for m in (8, 16, 128, 256, 512, 768)], "arch": 103,
         "multiprocessors": 148}, cache, source_root, cache / "pkg")
    assert sorted(identity_of(m)["tactic"][0] for m in compiles) == [128, 256], compiles
    assert peak[0] == 2, peak
    assert not reply["cached"]
    compiles.clear()
    assert all(request(m)["cached"] for m in (8, 16, 128, 256, 512, 768)) and not compiles
    assert sidecar.prepare_cute_dsl(
        {"entries": [entry(8), entry(512)], "arch": 103, "multiprocessors": 148},
        cache, source_root, cache / "pkg")["cached"]
    assert sidecar.prepare_cute_dsl({"entries": [], "arch": 103}, cache, source_root,
                                    cache / "pkg")["cached"]
    print("a layer's missing modules built side by side, each once")

    # More missing modules than jobs: no more than CUTE_PREPARE_JOBS build at
    # a time, and entries of one module are one job.
    compiles.clear()
    peak[0] = 0
    many = [1024 * n for n in range(1, sidecar.CUTE_PREPARE_JOBS + 3)]
    sidecar.prepare_cute_dsl({"entries": [entry(m) for m in many + many], "arch": 103,
                              "multiprocessors": 148}, cache, source_root, cache / "pkg")
    assert sorted(compiles) == many, compiles
    assert peak[0] == sidecar.CUTE_PREPARE_JOBS, peak
    print("side-by-side builds stay within the job limit")

    # Eight ranks prepare the same modules in the same order, more of them
    # than all the ranks can build in one round. Each module is built once,
    # and the ranks build different modules at the same moment, so more
    # builds run at once than one sidecar's job limit.
    compiles.clear()
    peak[0] = 0
    shared = [1024 * n for n in range(100, 100 + 10 * sidecar.CUTE_PREPARE_JOBS)]
    prepared = [None] * 8

    def prepare_rank(index):
        prepared[index] = sidecar.prepare_cute_dsl(
            {"entries": [entry(m) for m in shared], "arch": 103, "device": index,
             "multiprocessors": 148}, cache, source_root, cache / "pkg")

    ranks = [threading.Thread(target=prepare_rank, args=(i,)) for i in range(8)]
    for thread in ranks:
        thread.start()
    for thread in ranks:
        thread.join()
    assert sorted(compiles) == shared, compiles
    assert all(reply is not None for reply in prepared)
    assert peak[0] > 2 * sidecar.CUTE_PREPARE_JOBS, peak
    assert peak[0] <= 8 * sidecar.CUTE_PREPARE_JOBS, peak
    compiles.clear()
    assert all(request(m)["cached"] for m in shared) and not compiles
    print("eight ranks preparing the same modules built different ones at once, each once")

    # The Triton path: eight sidecars ask for one specialization at once.
    triton_compiles = []

    def compile_specialization(data):
        with state:
            triton_compiles.append(data)
        time.sleep(0.3)
        metadata = SimpleNamespace(name="kernel", num_warps=4, shared=0, launch_pdl=False, num_ctas=1)
        return SimpleNamespace(metadata=metadata, asm={"cubin": b"cubin"}), {}

    sidecar.triton_kernels = SimpleNamespace(
        PTXAS_OPTIONS=[], specialization_from_key=lambda name, key, arch: {"signature": key},
        compile_specialization=compile_specialization,
        check_native_launch=lambda name, signature, metadata: None)
    sidecar.qualified_name = lambda kernel: kernel
    sidecar.ptxas_identity = lambda arch: "ptxas"

    def triton_rank(index):
        replies[index] = sidecar.compile_request(
            {"kernel": "ops.kernel", "key": "i32,fp32", "arch": 90}, cache, cache / "pkg", "3.8.0")

    ranks = [threading.Thread(target=triton_rank, args=(i,)) for i in range(8)]
    for thread in ranks:
        thread.start()
    for thread in ranks:
        thread.join()
    assert len(triton_compiles) == 1, triton_compiles
    assert sorted(reply["cached"] for reply in replies) == [False] + [True] * 7
    assert len({reply["cubin"] for reply in replies}) == 1
    print("eight concurrent requests for one Triton kernel compiled it once")
