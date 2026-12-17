#!/usr/bin/env python3
"""Compile one TileLang kernel at run time (no GPU required).

No package ships TileLang kernels: the server's compile sidecar
(tools/aot/triton_compile_sidecar.py) reuses a `compile-server` child for kernels a
model needs, with the scalar arguments the server derived. Kernel
definitions come from the generated qvac_grid_triton_kernels package
(QVAC_GRID_PY_KERNELS_DIR, see tools/aot/extract_python_kernels.py);
nothing is imported from SGLang. The kernel factory is traced to TIR with
the given scalar arguments (tensor parameters are declared inside the
kernels and get placeholders), compiled for the device's SM with the pinned
tilelang (kernels/specs/compiler_releases.json), and emitted as:

  tvm_ffi_module  JITKernel.export_library(<output>): a TVM runtime module
                  the C++ runtime opens with tvm::ffi::Module::LoadFromFile
                  after loading the installed tilelang's libtvm_runtime.so
  cubin           the generated CUDA device source compiled with nvcc
"""

from __future__ import annotations

import kernel_specs

import argparse
import contextlib
import functools
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SPEC = kernel_specs.directory() / "compiler_releases.json"


def kernel_package_root() -> Path:
    """Directory holding the generated qvac_grid_triton_kernels package.

    tools/aot/extract_python_kernels.py writes it from the downloaded source
    release; the CMake build passes its location in QVAC_GRID_PY_KERNELS_DIR.
    """
    root = os.environ.get("QVAC_GRID_PY_KERNELS_DIR")
    if not root or not (Path(root) / "qvac_grid_triton_kernels").is_dir():
        raise SystemExit(
            "QVAC_GRID_PY_KERNELS_DIR must point at the output of "
            "tools/aot/extract_python_kernels.py (it contains qvac_grid_triton_kernels)")
    return Path(root)


def trace(entry: dict):
    module = importlib.import_module(entry["module"])
    impl = getattr(module, entry["function"])
    args = [None] * entry["tensor_args"] + list(entry["args"])
    return impl, impl.get_tir(*args, **entry["kwargs"])


# TileLang always compiles with -lineinfo; the debug sections it produces list
# the compile directory (a random temporary one) and the host's CUDA and
# TileLang install paths. Suppressing them and seeding nvcc's generated symbol
# names per kernel makes the output independent of the build host and run.
# (nvcc 13.0 added --frandom-seed; older releases reject it.)
@functools.cache
def nvcc_has_random_seed() -> bool:
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc")
    if not nvcc:
        return False
    help_text = subprocess.run([nvcc, "--help"], capture_output=True, text=True).stdout
    return "--frandom-seed" in help_text


def reproducible_flags(kernel_id: str) -> list[str]:
    flags = ["-Xptxas=-suppress-debug-info"]
    if nvcc_has_random_seed():
        flags.append(f"--frandom-seed={kernel_id}")
    return flags


def device_compile_options(pass_configs) -> list[str]:
    """The pass-config driven device options of tilelang/engine/lower.py
    (device_codegen's nvcc call): extra flags, --use_fast_math when
    TL_ENABLE_FAST_MATH is set, the ptxas register usage level."""
    import shlex
    from tilelang import PassConfigKey
    cfg = pass_configs or {}
    options: list[str] = []
    extra = cfg.get(PassConfigKey.TL_DEVICE_COMPILE_FLAGS, None)
    if extra:
        if isinstance(extra, str):
            options += shlex.split(extra)
        else:
            for flag in extra:
                options += shlex.split(flag) if isinstance(flag, str) else [str(flag)]
    if bool(cfg.get(PassConfigKey.TL_ENABLE_FAST_MATH, False)):
        options.append("--use_fast_math")
    level = cfg.get(PassConfigKey.TL_PTXAS_REGISTER_USAGE_LEVEL, None)
    if level is not None:
        options.append(f"--ptxas-options=--register-usage-level={int(level)}")
    return options


def compile_cubin(kernel_source: str, output: Path, arch: str, kernel_id: str,
                  pass_configs=None) -> None:
    import flashinfer
    import tilelang
    nvcc = os.environ.get("CUDACXX") or shutil.which("nvcc")
    if not nvcc:
        raise SystemExit("nvcc (or CUDACXX) is required for TileLang cubins")
    with tempfile.TemporaryDirectory() as scratch:
        source = Path(scratch) / "device_kernel.cu"
        source.write_text(kernel_source)
        # The device's architecture is passed explicitly.
        subprocess.run([
            nvcc, "-cubin", "-std=c++17", "-O3", f"-arch={arch}", "-DENABLE_BF16",
            *reproducible_flags(kernel_id), *device_compile_options(pass_configs),
            f"-I{Path(tilelang.__path__[0]) / 'src'}",
            f"-I{Path(flashinfer.__path__[0]) / 'data' / 'cutlass' / 'include'}",
            str(source), "-o", str(output)], check=True)


def compile_entry(entry: dict, arch: int, output: Path) -> dict:
    """Runtime compile (tools/aot/triton_compile_sidecar.py): build one
    TileLang module for the scalar arguments the server derived from the
    model and the device, with the pinned tilelang. Return the module and
    the TVM runtime it needs. Imports stay resident between requests."""
    import tilelang
    sys.path.insert(0, str(kernel_package_root()))
    spec = json.loads(SPEC.read_text())
    if tilelang.__version__.split("+")[0] != spec["tilelang_version"]:
        raise SystemExit(f"tilelang {tilelang.__version__} installed, specs are for "
                         f"{spec['tilelang_version']}")
    entry = dict(entry)
    kind = entry.get("kind", "tvm_ffi_module")
    if kind not in ("tvm_ffi_module", "cubin"):
        raise SystemExit(f"unknown TileLang artifact kind {kind}")
    entry.setdefault("id", entry["function"])
    # A kernel tilelang serves from its own disk cache carries no runtime
    # module to export; the sidecar caches the exported module instead.
    tilelang.disable_cache()
    # tilelang 0.1.12 accepts targets only in TVM's JSON dict form; the
    # arch-specific feature set ("a") as the package builds use.
    target = {"kind": "cuda", "arch": f"sm_{arch}a"}
    impl, tir = trace(entry)
    kernel = tilelang.compile(
        tir, target=target, execution_backend="tvm_ffi",
        pass_configs=getattr(impl, "pass_configs", None),
        compile_flags=reproducible_flags(entry["id"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    if kind == "cubin":
        # The device kernel alone, compiled by nvcc as the package build does;
        # its launch configuration comes from the device function's attributes
        # (constant thread extents, dynamic shared memory).
        functions = list(kernel.artifact.device_mod.functions.items())
        if len(functions) != 1:
            raise SystemExit(f"{entry['id']}: expected one device kernel, found {len(functions)}")
        attrs = functions[0][1].attrs
        extent = attrs["thread_extent"]
        threads = 1
        for axis in ("threadIdx.x", "threadIdx.y", "threadIdx.z"):
            if axis in extent:
                threads *= int(extent[axis])
        shared = int(attrs["dyn_shared_memory_buf"]) if "dyn_shared_memory_buf" in attrs else 0
        with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
            partial = Path(scratch) / output.name
            compile_cubin(kernel.get_kernel_source(), partial, f"sm_{arch}a", entry["id"],
                          getattr(impl, "pass_configs", None))
            partial.replace(output)
        return {"cubin": str(output), "symbol": f"{attrs['global_symbol']}",
                "threads": threads, "shared": shared}
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        partial = Path(scratch) / output.name
        kernel.export_library(str(partial))
        partial.replace(output)
    runtime = sorted(Path(tilelang.__path__[0]).rglob("libtvm_runtime.so"))
    if len(runtime) != 1:
        raise SystemExit(f"expected one libtvm_runtime.so in the tilelang package, "
                         f"found {len(runtime)}")
    return {"library": str(output), "tvm_runtime": str(runtime[0])}


def compile_one(args) -> int:
    print(json.dumps(compile_entry(json.loads(args.entry), args.arch, Path(args.output))),
          flush=True)
    return 0


def compile_server(arch: int) -> int:
    """One device/target per child; EOF closes it with its parent sidecar.

    Each request still traces, compiles and exports its own artifact with
    identical options. Only Python imports and compiler initialization are
    reused; the sidecar remains responsible for provenance and disk caching.
    """
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                meta = compile_entry(request["entry"], arch, Path(request["output"]))
            reply = {"ok": True, "metadata": meta}
        except (Exception, SystemExit) as error:
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"}
        print(json.dumps(reply), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command")
    one = sub.add_parser("compile-one", help="build one module at run time (JSON entry)")
    one.add_argument("--entry", required=True,
                     help='{"module": ..., "function": ..., "tensor_args": n, "args": [...], '
                          '"kwargs": {...}}')
    one.add_argument("--arch", type=int, required=True, help="SM of the device, e.g. 90")
    one.add_argument("--output", required=True)
    server = sub.add_parser("compile-server", help="compile JSON-line requests in one child")
    server.add_argument("--arch", type=int, required=True)
    args = parser.parse_args()
    if args.command == "compile-server":
        return compile_server(args.arch)
    if args.command != "compile-one":
        parser.error("commands: compile-one, compile-server")
    return compile_one(args)


if __name__ == "__main__":
    sys.exit(main())
