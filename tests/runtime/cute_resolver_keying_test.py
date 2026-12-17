#!/usr/bin/env python3
"""Resolved CuTe recipes build one library per kernel identity, not per M.

The sidecar asks the resolver (cute_dsl_kernels.py resolve-server) for the
identity the module cache keys a call by; calls sharing it share a
library, ATen selections build none, and a compile that disagrees with the
resolver is rejected."""
import json
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parents[2]
for name in ("triton_kernels", "deep_gemm_kernels", "extract_python_kernels"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.path.insert(0, str(root / "tools/aot"))
import triton_compile_sidecar as sidecar  # noqa: E402

assert set(sidecar.RESOLVED_CUTE_RECIPES) == {"sglang_bf16_gemm", "flashinfer_mm_fp4", "flashinfer_mm_mxfp8"}
recipes = {e["recipe"]: e for e in json.loads(
    (root / "kernels/specs/cute_dsl_kernels.json").read_text())["kernels"]}
for recipe in sidecar.RESOLVED_CUTE_RECIPES:
    assert recipes[recipe]["parameters"].get("M") == "runtime", recipe
# The resolver registry in the recipe file names the same recipes.
source = (root / "tools/aot/cute_dsl_kernels.py").read_text()
registry = source[source.index("RESOLVERS = {"):source.index("}", source.index("RESOLVERS = {"))]
for recipe in sidecar.RESOLVED_CUTE_RECIPES:
    assert f'"{recipe}"' in registry, recipe


def identity_of(m):
    # tgv-like: one kernel for small M, ATen for large M, another for mid M.
    if m >= 1024:
        return {"selected": False, "backend": "torch"}, None
    tactic = [64, 16] if m <= 64 else [128, 64] if m <= 256 else [256, 128]
    return {"selected": True, "backend": "tgv"}, {"backend": "tgv", "tactic": tactic}


class FakeResolver:
    calls = 0

    def resolve(self, entry, arch, multiprocessors):
        FakeResolver.calls += 1
        assert arch == 103 and multiprocessors == 148
        metadata, identity = identity_of(entry["parameters"]["M"])
        return {"ok": True, "metadata": metadata, "identity": identity}


compiles = []
mismatch = {"on": False}


def fake_run(command, env, capture_output, text):
    entry = json.loads(command[command.index("--entry") + 1])
    output = Path(command[command.index("--output") + 1])
    compiles.append(entry["parameters"]["M"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(b"library")
    runtime = output.parent / "runtime.so"
    runtime.write_bytes(b"runtime")
    metadata = dict(identity_of(entry["parameters"]["M"])[0])
    if mismatch["on"]:
        metadata["backend"] = "splitk"
    return SimpleNamespace(returncode=0, stderr="", stdout=json.dumps(
        {"library": str(output), "symbols": ["__tvm_ffi_bf16_gemm"],
         "cute_dsl_runtime": str(runtime), "metadata": metadata}))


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

    def request(m, recipe="sglang_bf16_gemm"):
        entry = {"recipe": recipe, "source": "python/kernel.py",
                 "parameters": {"M": m, "N": 6144, "K": 4096, "bias": False}}
        return sidecar.compile_cute_dsl({"entry": entry, "arch": 103, "multiprocessors": 148},
                                        cache, source_root, cache / "pkg")

    aten = request(4096)
    assert aten["library"] == "" and aten["symbols"] == [] and not compiles
    assert aten["metadata"] == {"selected": False, "backend": "torch"}
    first = request(8)
    second = request(16)
    assert compiles == [8], compiles
    assert first["library"] == second["library"] and not first["cached"] and second["cached"]
    assert second["metadata"] == {"selected": True, "backend": "tgv"}
    other = request(256)
    assert compiles == [8, 256] and other["library"] != first["library"]
    print("ATen calls build nothing; one library per identity across M passed")

    mismatch["on"] = True
    try:
        request(512)
    except RuntimeError as error:
        assert "resolver" in str(error)
    else:
        raise AssertionError("compile disagreeing with the resolver was accepted")
    print("compile/resolver disagreement rejected")
