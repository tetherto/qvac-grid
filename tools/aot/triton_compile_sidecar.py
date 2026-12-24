#!/usr/bin/env python3
"""Triton compile sidecar of qvac_grid_server (runtime-compile packages).

No package ships Triton cubins (every manifest sets triton_runtime_compile). When a launch needs a specialization that is not
loaded yet, the server sends the kernel and its Triton specialization key
here.
This process compiles it the way Triton's JIT would on that cache miss
(triton_kernels.specialization_from_key follows JITFunction._pack_args;
triton_kernels.compile_specialization: the pinned Triton, the build's ptxas
and Triton's options), and returns the cubin and its launch
metadata. The server loads and launches it itself; no Python runs on the launch
path.

Protocol: one JSON object per line. After start-up the sidecar prints
  {"ready": true, "triton": "<version>"}
then answers each request
  {"id": n, "kernel": "<name or qualified name>", "key": "<key>", "arch": 121}
with
  {"id": n, "ok": true, "cubin": "<path>", "symbol": ..., "num_warps": ...,
   "shared": ..., "launch_pdl": ..., "cluster_size": ..., "cached": bool,
   "seconds": ...}
or {"id": n, "ok": false, "error": "..."}.

FlashInfer modules use {"type":"flashinfer", "operation":..., "recipe_sha256":...,
"arch":...}. A worker invokes FlashInfer's JitSpec in an isolated workspace and
returns the external cache path, ABI, exports and SHA-256. Complete
source/compiler provenance is retained in the cache's module.json.

CuTe DSL modules use the same channel:
  {"id": n, "type": "cute_dsl", "entry": {"recipe": "<recipe>",
   "parameters": {...}[, "source": "<path under --sglang-root>"]}, "arch": 121,
   "device": <index among the server's visible CUDA devices>,
   "multiprocessors": <the device's SM count>}
is answered with
  {"id": n, "ok": true, "library": "<path>", "symbols": [...],
   "cute_dsl_runtime": "<path>", "cached": bool, "seconds": ...}
The recipe (tools/aot/cute_dsl_kernels.py, with the releases the spec pins)
runs in a child process on the requesting device (CUDA_VISIBLE_DEVICES set
to that device alone), so CUDA contexts and DSL state never stay in this
one. A layer that will ask for several modules names them first:
  {"id": n, "type": "cute_dsl_prepare", "entries": [<entry>, ...], "arch": ...,
   "device": ..., "multiprocessors": ...}
is answered with {"id": n, "ok": true, "cached": bool, "seconds": ...} once
every module is in the cache; the missing ones compile side by side, at most
CUTE_PREPARE_JOBS at a time, and a module another sidecar is building is
read once that build is done.

TileLang modules likewise:
  {"id": n, "type": "tilelang", "entry": {"module": ..., "function": ...,
   "tensor_args": n, "args": [...], "kwargs": {...}[, "kind": "cubin"]},
   "arch": 90, "device": ..., "multiprocessors": ...}
is answered with
  {"id": n, "ok": true, "library": "<path>", "tvm_runtime": "<path>",
   "cached": bool, "seconds": ...}
or, for "kind": "cubin" (the device kernel compiled by nvcc),
  {"id": n, "ok": true, "cubin": "<path>", "symbol": ..., "threads": ...,
   "shared": ..., "cached": bool, "seconds": ...}
(tools/aot/tilelang_kernels.py compile-server, the pinned tilelang, in a
reused child process isolated to the requesting device and target).

DeepGEMM kernels likewise:
  {"id": n, "type": "deep_gemm", "entry": {"header": ..., "function": ...,
   "template_arguments": [...]}, "arch": 90}
is answered with
  {"id": n, "ok": true, "cubin": "<path>", "symbol": ..., "cached": bool,
   "seconds": ...}
(tools/aot/deep_gemm_kernels.py compile-one: the kernel.cu of sgl-deep-gemm
and the nvcc command line of its DeepJIT, with the installed release's
headers, in a child process). The server derives the template arguments from
its configuration and the device.

Humming MoE GEMMs likewise:
  {"id": n, "type": "humming", "entry": {"quant_method": ..., "sublayer": ...,
   "shape_n": ..., "shape_k": ..., "num_experts": ..., "param_dtype": ...,
   "gemm_type": "indexed", "device_name": ...}, "arch": 90, "device": ...,
   "multiprocessors": ...}
is answered with
  {"id": n, "ok": true, "plan": {"layer_config": ..., "intervals": [...],
   "repack": {...}, ...}, "cached": bool, "seconds": ...}
(tools/aot/humming_kernels.py compile: the humming-kernels release's layer
preparation, device heuristics and NVRTC compile, in a child process on the
requesting device).

Kernel definitions come from the qvac_grid_triton_kernels package that
tools/aot/extract_python_kernels.py generates from the SGLang source the
build downloaded; it is generated into the cache directory on first start
(in a temporary directory renamed into place, so concurrent sidecars never
see a partial package). That source is never imported.

Every cache entry is keyed by what produces it: the request, the target SM,
the generated kernel package, the tool sources, the installed toolchain
(ptxas; nvcc; the C++ compiler) and releases, and the interpreter. An entry
is looked up and built under its lock file, so the ranks and servers that
share a cache directory build it once.
"""

from __future__ import annotations

import kernel_specs

import argparse
import atexit
import contextlib
import fcntl
import functools
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import triton_kernels  # noqa: E402  (tools/aot/triton_kernels.py)
import deep_gemm_kernels  # noqa: E402  (tools/aot/deep_gemm_kernels.py)
import humming_kernels  # noqa: E402  (tools/aot/humming_kernels.py)
import kernel_bundle
import extract_python_kernels  # noqa: E402  (tools/aot/extract_python_kernels.py)

REPO = HERE.parents[1]
MODULE_SPEC = kernel_specs.directory() / "python_kernel_modules.json"
PACKAGE = "qvac_grid_triton_kernels"
# Written into a generated kernel package after everything else.
COMPLETE = ".complete"
# Bump to invalidate every cache entry when the key layout changes.
KEY_FORMAT = 2


def log(message: str) -> None:
    print(f"triton_compile_sidecar: {message}", file=sys.stderr, flush=True)


def package_complete(root: Path) -> bool:
    return (root / PACKAGE / COMPLETE).is_file()


def upstream_source_digest(sglang_root: Path, module_spec: Path = MODULE_SPEC) -> str:
    """SHA-256 of the source files the extractor reads for the module
    spec (relative path and content, so a patched tree or another revision
    differs while the same content at another location does not)."""
    spec = json.loads(module_spec.read_text())
    extractor = extract_python_kernels.Extractor(sglang_root, spec)
    for entry in spec["modules"]:
        extractor.request(entry["module"], entry["kernels"])
    digest = hashlib.sha256()
    files = {m.path.relative_to(sglang_root).as_posix(): m.path
             for m in extractor.modules.values()}
    for rel in sorted(files):
        digest.update(rel.encode() + b"\0" + files[rel].read_bytes() + b"\0")
    return digest.hexdigest()


def kernel_package_key(sglang_root: Path, module_spec: Path = MODULE_SPEC) -> str:
    """The generated kernel package's key: the module spec, the extractor, the
    first-party kernels and the source it is extracted from."""
    digest = hashlib.sha256()
    first_party = REPO / "kernels" / "build" / "python_kernels"
    digest.update(b"spec\0" + module_spec.read_bytes())
    for path in [HERE / "extract_python_kernels.py", *sorted(first_party.rglob("*.py"))]:
        digest.update(str(path.relative_to(REPO)).encode() + b"\0" + path.read_bytes())
    digest.update(b"upstream\0" + upstream_source_digest(sglang_root, module_spec).encode())
    return digest.hexdigest()[:16]


def ensure_kernel_package(sglang_root: Path, cache_dir: Path) -> Path:
    """The generated kernel package for this repository's module spec, its
    first-party kernels, the extractor that writes it and the source files it
    extracts (kernel_package_key names its directory)."""
    spec_digest = kernel_package_key(sglang_root)
    root = cache_dir / f"python_kernels-{spec_digest}"
    if package_complete(root):
        return root
    cache_dir.mkdir(parents=True, exist_ok=True)
    if root.exists() and not package_complete(root):
        # Left by an interrupted generation (no completion marker): move it
        # aside first, so a concurrent sidecar never imports from it.
        log(f"discarding the incomplete kernel package {root}")
        trash = Path(tempfile.mkdtemp(prefix=f".{root.name}.discard.", dir=cache_dir))
        try:
            root.rename(trash / root.name)
            if package_complete(trash / root.name):
                # A concurrent sidecar completed it in the meantime: put it back.
                (trash / root.name).rename(root)
        except OSError:
            pass  # another sidecar moved or replaced it
        shutil.rmtree(trash, ignore_errors=True)
    if package_complete(root):
        return root
    log(f"generating the kernel package from {sglang_root} into {root}")
    staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=cache_dir))
    try:
        subprocess.run([sys.executable, str(HERE / "extract_python_kernels.py"),
                        "--sglang-root", str(sglang_root), "--output", str(staging)],
                       check=True, stdout=sys.stderr)
        if not package_complete(staging):
            raise RuntimeError(f"extract_python_kernels.py left no {PACKAGE}/{COMPLETE}")
        try:
            staging.rename(root)
        except OSError:
            # Another sidecar finished first; use its package.
            if not package_complete(root):
                raise
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return root


def qualified_name(kernel: str) -> str:
    """A kernel's qualified module name from the module spec."""
    if "." in kernel:
        return kernel
    modules = json.loads(MODULE_SPEC.read_text())["modules"]
    matches = [m["module"] for m in modules if kernel in m.get("kernels", [])]
    if len(matches) != 1:
        raise ValueError(f"kernel {kernel} is listed in {len(matches)} modules of "
                         f"kernels/specs/python_kernel_modules.json (need exactly one)")
    return f"{matches[0]}.{kernel}"


# --------------------------------------------------------------------------
# cache key material
# --------------------------------------------------------------------------
@functools.cache
def tool_digest(*tools: str) -> str:
    """SHA-256 of this script and the tools/aot sources that produce a binary."""
    digest = hashlib.sha256()
    for name in ("triton_compile_sidecar.py", *tools):
        digest.update(name.encode() + b"\0" + (HERE / name).read_bytes())
    return digest.hexdigest()


@functools.cache
def command_version(command: str) -> str:
    """`command --version`, as the toolchain identity in cache keys."""
    try:
        run = subprocess.run([command, "--version"], capture_output=True, text=True,
                             timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"cannot run {command} --version: {error}") from error
    if run.returncode != 0:
        raise RuntimeError(f"{command} --version failed: {(run.stderr or run.stdout).strip()}")
    return f"{shutil.which(command) or command}: {run.stdout.strip()}"


def installed_versions(*distributions: str) -> dict:
    versions = {}
    for name in distributions:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def interpreter() -> list:
    return [sys.executable, sys.version]


@functools.cache
def ptxas_identity(arch: int) -> str:
    """The assembler Triton uses for this SM (TRITON_PTXAS_*_PATH / knobs)."""
    from triton.backends.nvidia.compiler import get_ptxas
    return command_version(get_ptxas(arch).path)


def cache_digest(material: list) -> str:
    return hashlib.sha256(json.dumps([KEY_FORMAT, *material], sort_keys=True,
                                     default=str).encode()).hexdigest()[:32]


def device_environment(env: dict, request: dict) -> dict:
    """Runs a compile child on the requesting device: CUDA_VISIBLE_DEVICES
    names that device alone (the server's list entry for its index, or the
    index itself when the server sees every device)."""
    device = request.get("device")
    if device is None:
        return env
    device = int(device)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        env["CUDA_VISIBLE_DEVICES"] = str(device)
        return env
    entries = [entry.strip() for entry in visible.split(",") if entry.strip()]
    if not 0 <= device < len(entries):
        raise ValueError(f"device {device} is not among CUDA_VISIBLE_DEVICES={visible}")
    env["CUDA_VISIBLE_DEVICES"] = entries[device]
    return env


def write_json_atomically(path: Path, data: dict) -> None:
    partial = path.with_suffix(f".{os.getpid()}.partial")
    partial.write_text(json.dumps(data, indent=1) + "\n")
    partial.replace(path)


@contextlib.contextmanager
def cache_entry_lock(entry: Path, wait: bool = True):
    """Hold the cache entry's lock file while it is looked up and built.

    Every rank of a server, and every server sharing the cache directory, runs
    its own sidecar and asks for the same entries. The first one builds an
    entry; the others wait here and then read it. Yields whether the lock is
    held: with `wait` false, an entry another sidecar holds is not waited for."""
    entry.parent.mkdir(parents=True, exist_ok=True)
    with entry.with_name(entry.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        yield True


# --------------------------------------------------------------------------
# compiles
# --------------------------------------------------------------------------
def compile_request(request: dict, cache_dir: Path, kernel_root: Path,
                    triton_version: str) -> dict:
    name = qualified_name(request["kernel"])
    key, arch = request["key"], int(request["arch"])
    material = [triton_version, name, key, arch, triton_kernels.PTXAS_OPTIONS,
                kernel_root.name, tool_digest("triton_kernels.py"), ptxas_identity(arch), interpreter()]
    digest = cache_digest(material)
    cubin = cache_dir / "cubins" / f"{digest}.cubin"
    meta_path = cubin.with_suffix(".json")
    with cache_entry_lock(cubin):
        if cubin.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            return dict(meta, provenance=material, cubin=str(cubin), cached=True, seconds=0.0)
        start = time.monotonic()
        data = triton_kernels.specialization_from_key(name, key, arch)
        kernel, options = triton_kernels.compile_specialization(data)
        metadata = kernel.metadata
        triton_kernels.check_native_launch(name, data["signature"], metadata)
        meta = {"kernel": name, "key": key, "arch": arch, "symbol": metadata.name,
                "num_warps": metadata.num_warps, "shared": metadata.shared,
                "launch_pdl": bool(metadata.launch_pdl), "cluster_size": metadata.num_ctas,
                "triton": triton_version, "provenance": material}
        cubin.parent.mkdir(parents=True, exist_ok=True)
        # Write then rename, so a concurrent server never reads a partial file.
        partial = cubin.with_suffix(f".{os.getpid()}.partial")
        partial.write_bytes(kernel.asm["cubin"])
        partial.replace(cubin)
        write_json_atomically(meta_path, meta)
        return dict(meta, cubin=str(cubin), cached=False, seconds=time.monotonic() - start)


CUTE_DISTRIBUTIONS = ("nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-cu13", "flashinfer-python",
                      "flash-attn-4", "apache-tvm-ffi", "torch", "cuda-python")


def cute_source_fingerprints(spec: dict, sglang_root=None) -> dict[str, str]:
    """Hash declared installed sources before selecting a cached DSL module."""
    import importlib.metadata
    import fnmatch
    sources = {}
    for relative in spec.get("sglang_source_files", []):
        if sglang_root is None:
            raise RuntimeError("missing CuTe DSL SGLang source root")
        sources["sglang:" + relative] = hashlib.sha256((sglang_root / relative).read_bytes()).hexdigest()
    for name, patterns in spec.get("source_files", {}).items():
        distribution = importlib.metadata.distribution(name)
        files = distribution.files or []
        for pattern in patterns:
            matches = [f for f in files if fnmatch.fnmatch(str(f), pattern)]
            if not matches:
                raise RuntimeError(f"missing CuTe DSL source: {name}:{pattern}")
            for file in matches:
                path = distribution.locate_file(file)
                sources[f"{name}:{file}"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sources


def cute_upstream_source_fingerprints(spec: dict, root: Path) -> dict[str, str]:
    """Bind vendored CuTe kernels and their helpers to the external cache."""
    sources = {}
    for pattern in spec.get("upstream_source_globs", []):
        matches = sorted(p for p in root.glob(pattern) if p.is_file())
        if not matches:
            raise RuntimeError("missing upstream CuTe DSL source: " + pattern)
        for path in matches:
            sources[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return sources


class CuteResolver:
    """tools/aot/cute_dsl_kernels.py resolve-server, started on first use.

    Recipes whose M stays a runtime argument (cute_dsl_kernels.RESOLVERS)
    are resolved per call to the identity an in-process module cache keys the
    kernel by; the sidecar builds one library per identity. The resolver sees
    no GPU: selection is host-side."""

    def __init__(self, sglang_root: Path):
        env = dict(os.environ, QVAC_GRID_SGLANG_SOURCE_DIR=str(sglang_root),
                   CUDA_VISIBLE_DEVICES="")
        self.process = subprocess.Popen(
            [sys.executable, str(HERE / "cute_dsl_kernels.py"), "resolve-server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True, bufsize=1)
        ready = self.process.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError("CuTe DSL resolver failed to start")
        self.replies: dict = {}

    def resolve(self, entry: dict, arch: int, multiprocessors) -> dict:
        request = {"entry": entry, "device": {"sm": arch, "multiprocessors": multiprocessors}}
        key = json.dumps(request, sort_keys=True)
        if key not in self.replies:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("CuTe DSL resolver exited")
            reply = json.loads(line)
            if not reply.get("ok"):
                raise RuntimeError(f"CuTe DSL {entry['recipe']} selection failed: {reply.get('error')}")
            self.replies[key] = reply
        return self.replies[key]


RESOLVED_CUTE_RECIPES = ("sglang_bf16_gemm", "flashinfer_mm_fp4", "flashinfer_mm_mxfp8")


@functools.cache
def cute_resolver(sglang_root: Path) -> CuteResolver:
    return CuteResolver(sglang_root)


def cute_dsl_module(request: dict, cache_dir: Path, sglang_root: Path,
                    kernel_root: Path) -> dict:
    """The module an entry resolves to: its cache path and what its build
    records, or the reply of an entry that needs no module."""
    entry, arch = request["entry"], int(request["arch"])
    identity = entry
    selection = None
    if entry["recipe"] in RESOLVED_CUTE_RECIPES:
        start = time.monotonic()
        resolved = cute_resolver(sglang_root).resolve(entry, arch, request.get("multiprocessors"))
        selection = resolved["metadata"]
        if resolved["identity"] is None:
            # This call runs ATen: no module.
            return dict(reply=dict(library="", symbols=[], cute_dsl_runtime="", metadata=selection,
                                   kernel=entry["recipe"], cached=True,
                                   seconds=time.monotonic() - start))
        identity = {key: value for key, value in entry.items() if key != "parameters"}
        identity["identity"] = resolved["identity"]
    cute_spec = json.loads((kernel_specs.directory() / "cute_dsl_kernels.json").read_text())
    recipe_spec = next(e for e in cute_spec["kernels"] if e["recipe"] == entry["recipe"])
    source_sha256 = cute_source_fingerprints(recipe_spec, sglang_root)
    source_sha256.update(cute_upstream_source_fingerprints(recipe_spec, sglang_root))
    material = [identity, arch, request.get("multiprocessors"),
                [e["dependencies"] for e in cute_spec["kernels"]
                 if e["recipe"] == entry["recipe"]][:1],
                kernel_root.name, tool_digest("cute_dsl_kernels.py"),
                command_version(os.environ.get("CXX", "c++")),
                installed_versions(*CUTE_DISTRIBUTIONS), interpreter()]
    if source_sha256:
        material.append(source_sha256)
    if entry.get("source"):
        material.append(hashlib.sha256((sglang_root / entry["source"]).read_bytes()).hexdigest())
    return dict(library=cache_dir / "cute_dsl" / f"{cache_digest(material)}.so",
                selection=selection, source_sha256=source_sha256)


def build_cute_dsl(request: dict, module: dict, sglang_root: Path,
                   wait: bool = True) -> dict | None:
    """Reads the module from the cache or builds it. With `wait` false,
    returns None when another sidecar holds the module's entry."""
    entry, library = request["entry"], module["library"]
    selection, source_sha256 = module["selection"], module["source_sha256"]
    meta_path = library.with_suffix(".json")
    with cache_entry_lock(library, wait) as held:
        if not held:
            return None
        if library.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            # The runtime copy it names lives outside the entry; rebuild if gone.
            if Path(meta.get("cute_dsl_runtime", "")).is_file():
                if selection is not None:
                    meta["metadata"] = selection
                return dict(meta, cached=True, seconds=0.0)
        start = time.monotonic()
        env = device_environment(dict(os.environ, QVAC_GRID_SGLANG_SOURCE_DIR=str(sglang_root)),
                                 request)
        run = subprocess.run([sys.executable, str(HERE / "cute_dsl_kernels.py"), "compile-one",
                              "--entry", json.dumps(entry), "--output", str(library)],
                             env=env, capture_output=True, text=True)
        sys.stderr.write(run.stderr)
        if run.returncode != 0:
            raise RuntimeError(f"CuTe DSL {entry['recipe']} failed: "
                               f"{(run.stderr or run.stdout).strip()[-800:]}")
        meta = json.loads(run.stdout.strip().splitlines()[-1])
        meta.update(recipe=entry["recipe"], kernel=entry["recipe"], source_sha256=source_sha256)
        if selection is not None and meta.get("metadata") != selection:
            raise RuntimeError(f"CuTe DSL {entry['recipe']} compile selected {meta.get('metadata')}, "
                               f"resolver {selection}")
        write_json_atomically(meta_path, meta)
        return dict(meta, cached=False, seconds=time.monotonic() - start)


def compile_cute_dsl(request: dict, cache_dir: Path, sglang_root: Path,
                     kernel_root: Path) -> dict:
    module = cute_dsl_module(request, cache_dir, sglang_root, kernel_root)
    return module["reply"] if "reply" in module else build_cute_dsl(request, module, sglang_root)


# Module builds one request runs side by side. Each build is a child process
# that opens a CUDA context on the rank's GPU while the model loads, so the
# count bounds that transient memory. Each rank's sidecar has its own count.
CUTE_PREPARE_JOBS = 4


def prepare_cute_dsl(request: dict, cache_dir: Path, sglang_root: Path,
                     kernel_root: Path) -> dict:
    """Builds the missing modules of several entries, at most
    CUTE_PREPARE_JOBS at a time. Entries of one module are one job.

    Every rank's sidecar is asked for the same modules in the same order. A
    module another sidecar is building is skipped and read once that build
    is done, so the ranks build different modules at the same moment and
    each module is built once (cache_entry_lock)."""
    entries = request["entries"]
    start = time.monotonic()
    modules = {}
    for entry in entries:
        entry_request = dict(request, entry=entry)
        module = cute_dsl_module(entry_request, cache_dir, sglang_root, kernel_root)
        if "reply" not in module:
            modules.setdefault(module["library"], (entry_request, module))
    replies = []
    if modules:
        jobs = list(modules.values())

        def build(job, wait):
            return build_cute_dsl(job[0], job[1], sglang_root, wait)

        with ThreadPoolExecutor(max_workers=min(len(jobs), CUTE_PREPARE_JOBS)) as pool:
            first = list(pool.map(lambda job: build(job, False), jobs))
            held_elsewhere = [job for job, reply in zip(jobs, first) if reply is None]
            replies = [reply for reply in first if reply is not None]
            replies += pool.map(lambda job: build(job, True), held_elsewhere)
    return dict(kernel=f"{len(modules)} CuTe DSL modules of {len(entries)} entries",
                cached=all(reply["cached"] for reply in replies),
                seconds=time.monotonic() - start)


@functools.cache
def inductor_source_fingerprints(operation: str, sglang_root: Path) -> dict:
    from inductor_kernels import recipe
    spec, _ = recipe(operation, sglang_root)
    return cute_source_fingerprints(spec, sglang_root)


def compile_inductor(request: dict, cache_dir: Path, sglang_root: Path) -> dict:
    from inductor_kernels import recipe
    entry = request["entry"]
    spec, _ = recipe(entry["operation"], sglang_root)
    material = [entry, spec, inductor_source_fingerprints(entry["operation"], sglang_root),
                request["arch"], request["multiprocessors"],
                installed_versions("torch", "triton"), interpreter(),
                ptxas_identity(request["arch"]),
                tool_digest("inductor_kernels.py", "inductor_reference.py")]
    output = cache_dir / "inductor" / cache_digest(material)
    with cache_entry_lock(output):
        output.mkdir(parents=True, exist_ok=True)
        receipt = output / "plan.json"
        if receipt.is_file():
            plan = json.loads(receipt.read_text())
            if all(Path(k["cubin"]).is_file() and
                   hashlib.sha256(Path(k["cubin"]).read_bytes()).hexdigest() == k["sha256"]
                   for k in plan["launches"]):
                return dict(plan=plan, kernel=entry["operation"], cached=True, seconds=0.0)
        start = time.monotonic()
        env = device_environment(dict(os.environ, QVAC_GRID_SGLANG_SOURCE_DIR=str(sglang_root)), request)
        run = subprocess.run([sys.executable, str(HERE / "inductor_kernels.py"),
                              "--entry", json.dumps(entry), "--output", str(output)],
                             env=env, capture_output=True, text=True)
        sys.stderr.write(run.stderr)
        if run.returncode:
            raise RuntimeError(f"Inductor {entry['operation']} failed: " + (run.stderr or run.stdout)[-1600:])
        plan = json.loads(run.stdout.strip().splitlines()[-1])
        plan["provenance"] = material
        write_json_atomically(receipt, plan)
        return dict(plan=plan, kernel=entry["operation"], cached=False, seconds=time.monotonic() - start)


class TileLangCompiler:
    """Keep imports/compiler state outside the sidecar's Triton interpreter.

    The child inherits the sidecar's process group, so the C++ supervisor's
    timeout/shutdown also kills an in-flight compile and its descendants.
    """

    def __init__(self, arch: int, environment: tuple):
        self.process = subprocess.Popen(
            [sys.executable, str(HERE / "tilelang_kernels.py"), "compile-server",
             "--arch", str(arch)], env=dict(environment),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        atexit.register(self.close)
        ready = self.process.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            self.close()
            raise RuntimeError("TileLang compiler failed to start")

    def compile(self, entry: dict, output: Path) -> dict:
        try:
            self.process.stdin.write(json.dumps({"entry": entry, "output": str(output)}) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError as error:
            raise RuntimeError("TileLang compiler exited") from error
        if not line:
            raise RuntimeError("TileLang compiler exited")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(f"TileLang {entry.get('function')} failed: {reply.get('error')}")
        return reply["metadata"]

    def close(self) -> None:
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.process.stdout.close()


@functools.cache
def tilelang_compiler(arch: int, environment: tuple) -> TileLangCompiler:
    return TileLangCompiler(arch, environment)


def compile_tilelang(request: dict, cache_dir: Path, kernel_root: Path) -> dict:
    entry, arch = request["entry"], int(request["arch"])
    env = device_environment(dict(os.environ, QVAC_GRID_PY_KERNELS_DIR=str(kernel_root)),
                             request)
    # TileLang cubins are compiled by nvcc: the toolkit of the configured
    # ptxas unless CUDACXX names one (tilelang_kernels.py uses CUDACXX, else
    # the nvcc on PATH).
    ptxas = os.environ.get("TRITON_PTXAS_BLACKWELL_PATH") or os.environ.get("TRITON_PTXAS_PATH")
    if "CUDACXX" not in env and ptxas and (Path(ptxas).parent / "nvcc").is_file():
        env["CUDACXX"] = str(Path(ptxas).parent / "nvcc")
    nvcc = env.get("CUDACXX") or shutil.which("nvcc")
    releases = json.loads((kernel_specs.directory() / "compiler_releases.json").read_text())
    material = [entry, arch, releases["tilelang_version"],
                hashlib.sha256(MODULE_SPEC.read_bytes()).hexdigest(),
                kernel_root.name, tool_digest("tilelang_kernels.py"),
                command_version(nvcc) if nvcc else None,
                installed_versions("tilelang", "flashinfer-python", "apache-tvm-ffi"),
                interpreter()]
    digest = cache_digest(material)
    suffix = ".cubin" if entry.get("kind") == "cubin" else ".so"
    library = cache_dir / "tilelang" / f"{digest}{suffix}"
    meta_path = library.with_suffix(".json")
    with cache_entry_lock(library):
        if library.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            # A module entry names the installed tilelang's TVM runtime by
            # absolute path; recompile if it moved.
            if "tvm_runtime" not in meta or Path(meta["tvm_runtime"]).is_file():
                return dict(meta, provenance=material, cached=True, seconds=0.0)
        start = time.monotonic()
        meta = tilelang_compiler(arch, tuple(sorted(env.items()))).compile(entry, library)
        meta.update(kernel=entry.get("function"), provenance=material)
        write_json_atomically(meta_path, meta)
        return dict(meta, cached=False, seconds=time.monotonic() - start)


def compile_deep_gemm(request: dict, cache_dir: Path) -> dict:
    entry, arch = request["entry"], int(request["arch"])
    deep_gemm_kernels.validate(entry)
    nvcc = deep_gemm_kernels.nvcc_path()
    material = [entry, arch, deep_gemm_kernels.pinned_version(),
                tool_digest("deep_gemm_kernels.py"), command_version(nvcc),
                installed_versions("sgl-deep-gemm"), interpreter()]
    root = cache_dir / "deep_gemm" / cache_digest(material)
    meta_path = root / "kernel.json"
    with cache_entry_lock(root):
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text())
            return dict(meta, provenance=material, cubin=str(root / "kernel.cubin"), cached=True, seconds=0.0)
        start = time.monotonic()
        # Compile into a staging directory, then rename the whole directory into
        # place, so a concurrent server never sees a partial entry.
        root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=root.parent))
        try:
            env = dict(os.environ, CUDACXX=nvcc)
            run = subprocess.run([sys.executable, str(HERE / "deep_gemm_kernels.py"), "compile-one",
                                  "--entry", json.dumps(entry), "--arch", str(arch),
                                  "--output", str(staging)],
                                 env=env, capture_output=True, text=True)
            sys.stderr.write(run.stderr)
            if run.returncode != 0:
                raise RuntimeError(f"DeepGEMM {entry['function']} failed: "
                                   f"{(run.stderr or run.stdout).strip()[-1200:]}")
            meta = json.loads(run.stdout.strip().splitlines()[-1])
            meta.pop("cubin")
            meta.update(kernel=entry["function"], entry=entry, arch=arch, provenance=material)
            write_json_atomically(staging / "kernel.json", meta)
            try:
                staging.rename(root)
            except OSError:
                # Another server compiled it first; use that entry.
                if not meta_path.is_file():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
        return dict(meta, cubin=str(root / "kernel.cubin"), cached=False,
                    seconds=time.monotonic() - start)


def compile_humming(request: dict, cache_dir: Path) -> dict:
    """One humming expert GEMM (tools/aot/humming_kernels.py) on the requesting
    device. The entry carries the device's name and SM count, which the
    release's heuristics read; the cache key adds the release, the tool and the
    interpreter. Cubins are copied into the entry and verified by SHA-256."""
    entry = request["entry"]
    humming_kernels.validate(entry)
    material = [entry, int(request["arch"]), request.get("multiprocessors"),
                humming_kernels.pinned_version(), humming_kernels.spec_digest(),
                installed_versions("humming-kernels", "torch"),
                tool_digest("humming_kernels.py"), interpreter()]
    root = cache_dir / "humming" / cache_digest(material)
    receipt = root / "plan.json"

    def plan_files(plan: dict):
        files = [plan["repack"], *plan["intervals"]]
        if plan["activation_bits"] == 8:
            files.extend([plan["process_mxfp4"], *plan["quant_intervals"]])
        return files

    def verified(plan: dict) -> bool:
        files = plan_files(plan)
        return all((root / f["cubin"]).is_file() and
                   hashlib.sha256((root / f["cubin"]).read_bytes()).hexdigest() == f["sha256"]
                   for f in files)

    def located(plan: dict) -> dict:
        plan = json.loads(json.dumps(plan))
        for f in plan_files(plan):
            f["cubin"] = str(root / f["cubin"])
        return plan

    with cache_entry_lock(root):
        if receipt.is_file():
            plan = json.loads(receipt.read_text())
            if verified(plan):
                return dict(plan=located(plan), kernel=f"humming {entry['sublayer']}", cached=True,
                            seconds=0.0)
        start = time.monotonic()
        root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{root.name}.", dir=root.parent))
        try:
            # humming's own content-addressed JIT cache (one per sidecar cache),
            # shared by every entry: identical kernels compile once.
            env = device_environment(dict(os.environ, HUMMING_CACHE_DIR=str(cache_dir / "humming" / "jit")),
                                     request)
            run = subprocess.run([sys.executable, str(HERE / "humming_kernels.py"), "compile",
                                  "--entry", json.dumps(entry), "--output", str(staging)],
                                 env=env, capture_output=True, text=True)
            sys.stderr.write(run.stderr)
            if run.returncode:
                raise RuntimeError(f"humming {entry['sublayer']} failed: "
                                   + (run.stderr or run.stdout).strip()[-1600:])
            plan = json.loads(run.stdout.strip().splitlines()[-1])
            plan["provenance"] = material
            write_json_atomically(staging / "plan.json", plan)
            try:
                staging.rename(root)
            except OSError:
                if not receipt.is_file():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
        plan = json.loads(receipt.read_text())
        if not verified(plan):
            raise RuntimeError(f"humming cache entry {root} failed SHA-256 verification")
        return dict(plan=located(plan), kernel=f"humming {entry['sublayer']}", cached=False,
                    seconds=time.monotonic() - start)


def compile_flashinfer(request: dict, cache_dir: Path) -> dict:
    run = subprocess.run([sys.executable, str(HERE / "flashinfer_runtime.py"),
                          "--operation", request["operation"], "--arch", str(request["arch"]),
                          "--recipe-sha256", request["recipe_sha256"], "--cache-dir", str(cache_dir)],
                         capture_output=True, text=True)
    sys.stderr.write(run.stderr)
    if run.returncode:
        raise RuntimeError("FlashInfer runtime compilation failed: " + (run.stderr or run.stdout)[-1600:])
    return json.loads(run.stdout.strip().splitlines()[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sglang-root", type=Path, required=True,
                        help="the SGLang source tree the build downloaded")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--bundle-record-dir", type=Path)
    args = parser.parse_args()

    import triton
    pinned = triton_kernels.pinned_version()
    if triton.__version__ != pinned:
        print(json.dumps({"ready": False, "error": f"triton {triton.__version__} installed, "
                                                   f"the kernel specs pin {pinned}"}), flush=True)
        return 1
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TRITON_CACHE_DIR", str(args.cache_dir / "triton"))
    try:
        root = ensure_kernel_package(args.sglang_root, args.cache_dir)
    except Exception as error:
        print(json.dumps({"ready": False, "error": f"cannot generate the kernel package: "
                                                   f"{type(error).__name__}: {error}"}),
              flush=True)
        return 1
    sys.path.insert(0, str(root))
    os.environ["QVAC_GRID_PY_KERNELS_DIR"] = str(root)
    print(json.dumps({"ready": True, "triton": triton.__version__}), flush=True)

    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        try:
            if request.get("type") == "flashinfer_cubin":
                run = subprocess.run([sys.executable, str(HERE / "flashinfer_runtime.py"),
                    "--cubin-name", request["name"], "--cubin-sha256", request["sha256"],
                    "--cache-dir", str(args.cache_dir)], capture_output=True, text=True)
                sys.stderr.write(run.stderr)
                if run.returncode:
                    raise RuntimeError("FlashInfer cubin fetch failed: " + (run.stderr or run.stdout)[-1600:])
                reply = json.loads(run.stdout.strip().splitlines()[-1])
                reply["provenance"] = json.loads(Path(reply["path"]).with_suffix(".json").read_text())
            elif request.get("type") == "flashinfer":
                reply = compile_flashinfer(request, args.cache_dir)
            elif request.get("type") == "cute_dsl":
                reply = compile_cute_dsl(request, args.cache_dir, args.sglang_root, root)
            elif request.get("type") == "cute_dsl_prepare":
                reply = prepare_cute_dsl(request, args.cache_dir, args.sglang_root, root)
            elif request.get("type") == "tilelang":
                reply = compile_tilelang(request, args.cache_dir, root)
            elif request.get("type") == "inductor":
                reply = compile_inductor(request, args.cache_dir, args.sglang_root)
            elif request.get("type") == "deep_gemm":
                reply = compile_deep_gemm(request, args.cache_dir)
            elif request.get("type") == "humming":
                reply = compile_humming(request, args.cache_dir)
            else:
                reply = compile_request(request, args.cache_dir, root, triton.__version__)
            if args.bundle_record_dir:
                kernel_bundle.record_reply(args.bundle_record_dir, request, reply)
            reply.update(id=request.get("id"), ok=True)
            log(f"{'cached' if reply['cached'] else 'compiled'} {reply['kernel']} "
                f"({reply['seconds']:.1f} s)")
        except Exception as error:  # report, keep serving
            reply = {"id": request.get("id"), "ok": False,
                     "error": f"{type(error).__name__}: {error}"}
            log(f"failed {request.get('kernel') or request.get('entry')}: {reply['error']}")
        print(json.dumps(reply), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
