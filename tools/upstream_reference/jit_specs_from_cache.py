#!/usr/bin/env python3
"""Derive kernels/specs/tvm_ffi_modules.json entries from an SGLang JIT cache.

Development tool. The server's load_jit builds each
module once per GPU under <SGLANG_CACHE_DIR>/jit/<arch>/<module>/build-*/deps-*/:
a generated cuda.cu that includes the kernel header(s) and exports the
template instantiations, and a build.ninja with the exact nvcc flags.
cmake/QvacGridTvmFfiModules.cmake compiles the same wrapper with load_jit's
default flags, so each cached module maps onto one spec entry:

  cuda_files            headers cuda.cu includes, relative to kernels/jit/csrc
  wrappers              [export, instantiation] of each TVM_FFI_DLL_EXPORT_TYPED_FUNC
  extra_cuda_cflags     nvcc flags beyond load_jit's defaults
  include_dirs          further -I directories inside kernels/jit/csrc
  include_dependencies  "cutlass" (FlashInfer's CUTLASS copy, DeepGEMM's
                        headers) or "flashinfer", as load_jit adds them

Running the reference server for a model on a GPU therefore lists every
tvm-ffi module that model needs there, with its exact build.

  jit_specs_from_cache.py <cache>/jit/sm103a --target sm103 --package deepseek_v41_tp4 \\
      [--spec kernels/specs/tvm_ffi_modules.json] > entries.json

With --spec, an entry whose id the spec already has is checked against it
(same sources and exports) and only its id is reported; a mismatch fails.
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

CSRC = "/python/sglang/kernels/jit/csrc/"
EXPORT = re.compile(r"TVM_FFI_DLL_EXPORT_TYPED_FUNC\((\w+),\s*\((.*)\)\);")
INCLUDE = re.compile(r'#include "([^"]+)"')
# Flags from get_default_target_flags() and the wrapper build's own; the
# spec builder adds the same ones (cmake/QvacGridTvmFfiModules.cmake).
DEFAULT_FLAGS = {"-Xcompiler", "-fPIC", "-std=c++20", "-O3", "--expt-relaxed-constexpr"}
DEFAULT_PREFIXES = ("-gencode=", "-DSGL_CUDA_ARCH=")
DEFAULT_INCLUDES = ("tvm_ffi/include", "kernels/jit/include")


def module_entry(build: Path, target: str, package: str) -> dict:
    """One spec entry from one completed JIT build directory."""
    name = build.parents[1].name
    source = (build / "cuda.cu").read_text()
    files = [inc.split(CSRC, 1)[1] for inc in INCLUDE.findall(source) if CSRC in inc]
    if not files:
        raise ValueError(f"{name}: cuda.cu includes nothing from kernels/jit/csrc")
    wrappers = [[export, call.strip()] for export, call in EXPORT.findall(source)]
    if not wrappers:
        raise ValueError(f"{name}: cuda.cu exports nothing")
    lines = (build / "build.ninja").read_text().splitlines()
    flags = next((line for line in lines if line.startswith("cudaflags =")), None)
    if flags is None:
        raise ValueError(f"{name}: build.ninja has no cudaflags")
    extra, dirs, deps = [], [], []
    for token in shlex.split(flags.split("=", 1)[1]):
        if token in DEFAULT_FLAGS or token.startswith(DEFAULT_PREFIXES):
            continue
        if not token.startswith("-I"):
            extra.append(token)
            continue
        path = token[2:]
        if path.endswith(DEFAULT_INCLUDES):
            continue
        if CSRC in path + "/":
            directory = (path + "/").split(CSRC, 1)[1].rstrip("/")
            if directory not in dirs:
                dirs.append(directory)
            continue
        if "cutlass" in path or "deep_gemm" in path:
            dependency = "cutlass"
        elif "flashinfer" in path:
            dependency = "flashinfer"
        else:
            raise ValueError(f"{name}: unrecognised include path {path}")
        if dependency not in deps:
            deps.append(dependency)
    ident = name.removeprefix("sgl_kernel_jit_")
    entry = {"id": ident, "output": "libqvac_grid_jit_" + ident, "targets": [target],
             "packages": [package], "cuda_files": files, "wrappers": wrappers,
             "extra_cuda_cflags": extra, "legacy_files": []}
    if deps:
        entry["include_dependencies"] = deps
    if dirs:
        entry["include_dirs"] = dirs
    return entry


def cached_entries(root: Path, target: str, package: str) -> list[dict]:
    entries = []
    for module in sorted(path for path in root.iterdir() if path.is_dir()):
        builds = sorted(module.glob("build-*/deps-*"), key=lambda path: path.stat().st_mtime)
        builds = [build for build in builds if (build / "cuda.cu").is_file()]
        if not builds:
            raise ValueError(f"{module.name}: no completed build")
        entries.append(module_entry(builds[-1], target, package))
    return entries


def same_build(spec_entry: dict, entry: dict) -> bool:
    def canonical(wrappers):
        return [[export, re.sub(r"\s+", "", call)] for export, call in wrappers]
    return (spec_entry["cuda_files"] == entry["cuda_files"]
            and canonical(spec_entry["wrappers"]) == canonical(entry["wrappers"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cache", type=Path, help="upstream JIT cache directory of one GPU (<cache>/jit/<arch>)")
    parser.add_argument("--target", required=True, help="package target, e.g. sm103")
    parser.add_argument("--package", required=True, help="package the entries belong to")
    parser.add_argument("--spec", type=Path, help="existing tvm_ffi_modules.json to check against")
    args = parser.parse_args()
    entries = cached_entries(args.cache, args.target, args.package)
    result = {"new": entries, "existing": []}
    if args.spec:
        spec = {module["id"]: module for module in json.loads(args.spec.read_text())["modules"]}
        result["new"] = []
        for entry in entries:
            known = spec.get(entry["id"])
            if known is None:
                result["new"].append(entry)
            elif same_build(known, entry):
                result["existing"].append(entry["id"])
            else:
                raise SystemExit(f"{entry['id']}: the spec entry differs from upstream's build")
    json.dump(result, sys.stdout, indent=1)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
