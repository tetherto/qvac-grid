#!/usr/bin/env python3
"""Sidecars that share a cache build each entry once.

Every rank runs its own compile sidecar and asks for the same modules. An
entry is looked up and built under its lock file, so one sidecar builds it
and the others wait and read it; prepare_cute_dsl builds a layer's missing
modules side by side."""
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
    return {"backend": "tgv", "tactic": [64, 16] if m <= 64 else [128, 64] if m <= 256 else [256, 128]}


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

# Every compile path that owns a cache entry builds it under the entry lock.
source = (root / "tools/aot/triton_compile_sidecar.py").read_text()
for function in ("compile_request", "compile_cute_dsl", "compile_inductor", "compile_tilelang",
                 "compile_deep_gemm", "compile_humming"):
    body = source[source.index(f"def {function}("):]
    body = body[:body.index("\n\n\n")]
    assert "with cache_entry_lock(" in body, function
print("every cache path holds the entry lock")
