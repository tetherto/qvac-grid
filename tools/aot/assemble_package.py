#!/usr/bin/env python3
"""Assemble an AOT package directory and its format-4 manifest from builds.

Development/release tool. Collects every artifact the kernel specs assign to
--package for --target from the AOT output directory (each next to its
.provenance.json), copies them into --output, and writes manifest.json with
one format-4 record (production ABI) per file:

  kernels/specs/tvm_ffi_modules.json      sglang JIT kernel modules
  kernels/specs/flashinfer_jit_modules.json  FlashInfer runtime recipe metadata
  kernels/specs/c10_libraries.json        sgl-kernel LibTorch operator libraries

FlashInfer, Triton, TileLang and CuTe DSL binaries are never packaged: the server
compiles them at run time, and every manifest sets triton_runtime_compile.

--data FILE=PATH adds a verified package data file (for example recorded
autotuner tables), listed under "data_files" by the stem of FILE. refresh_package.py keeps updating records in place after
this initial assembly.

--only OPERATION (repeatable) adds spec entries to an existing package instead:
only those operations are collected from --built, their records replace any
existing ones, --data files are added or replaced, and every other record,
data file, FlashInfer recipe and top-level field of --output/manifest.json is
kept as it is.
"""

from __future__ import annotations

import argparse
import kernel_specs
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2] / "tools"))
from sglang_commit import SGLANG_COMMIT  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SPECS = kernel_specs.directory()
PINNED_COMMIT = SGLANG_COMMIT


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(built: Path) -> dict:
    sidecar = built.with_name(built.name + ".provenance.json")
    if not sidecar.exists():
        raise SystemExit(f"{built} has no provenance sidecar")
    return json.loads(sidecar.read_text())


def tvm_ffi_exports(library: Path) -> list[str]:
    out = subprocess.run(["nm", "-D", "--defined-only", str(library)],
                         capture_output=True, text=True, check=True).stdout
    return sorted({line.split()[-1] for line in out.splitlines()
                   if line.split() and line.split()[-1].startswith("__tvm_ffi_")
                   and not line.split()[-1].startswith("__tvm_ffi__")})


def collect(package: str, target: str, arch_tag: str) -> list[tuple[str, dict]]:
    """(built file name, record fields) for every spec artifact of the package."""
    items = []
    for entry in json.loads((SPECS / "tvm_ffi_modules.json").read_text())["modules"]:
        if kernel_specs.ships(entry, package, target):
            items.append((f"{entry['output']}_{arch_tag}.so", {
                "semantic_operation": entry["id"], "abi_family": "tvm_ffi",
                "selectors": {**entry.get("selectors", {}), "wrappers": ",".join(
                    [w[0] for w in entry["wrappers"]] + entry.get("source_exports", []))}}))
    for entry in json.loads((SPECS / "c10_libraries.json").read_text())["libraries"]:
        if kernel_specs.ships(entry, package, target):
            items.append((entry["output"].format(arch_tag=arch_tag), {
                "semantic_operation": entry["entrypoints"][0].replace("::", "_"), "abi_family": "c10_dispatcher",
                "entrypoints": entry["entrypoints"],
                "selectors": {"library": entry["id"]}}))
    # A TP-independent entry has no rank count compiled into its ABI or
    # launch specialization. Shape-specific entries remain separate records.
    capabilities = {}
    for name, key in [("tvm_ffi_modules.json", "modules"),
                      ("flashinfer_jit_modules.json", "modules"),
                      ("c10_libraries.json", "libraries")]:
        for entry in json.loads((SPECS / name).read_text())[key]:
            if entry.get("tp_independent"):
                operation = entry["id"]
                if key == "libraries":
                    operation = entry["entrypoints"][0].replace("::", "_")
                capabilities[operation] = True
    for _, fields in items:
        if capabilities.get(fields["semantic_operation"]):
            fields["selectors"]["tp_independent"] = "true"
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-commit", default=PINNED_COMMIT)
    parser.add_argument("--package", required=True)
    parser.add_argument("--target", required=True, help="artifact target, e.g. sm120")
    parser.add_argument("--manifest-id", required=True)
    parser.add_argument("--architecture", action="append", required=True)
    parser.add_argument("--tensor-parallel-size", type=int, required=True)
    parser.add_argument("--built", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", action="append", default=[],
                        help="NAME=PATH package data file")
    parser.add_argument("--only", action="append", default=[],
                        help="merge only this spec operation into the existing package")
    args = parser.parse_args()
    arch_tag = f"{args.target}a"

    from flashinfer_runtime import runtime_records
    from refresh_package import update_record
    args.output.mkdir(parents=True, exist_ok=True)
    if any("flashinfer" in p.name.lower() and p.suffix in (".so", ".cubin", ".cu") for p in args.output.iterdir()):
        raise SystemExit("remove stale FlashInfer binaries from output; FlashInfer is runtime-only")
    existing = None
    items = collect(args.package, args.target, arch_tag)
    if args.only:
        existing = json.loads((args.output / "manifest.json").read_text())
        unknown = set(args.only) - {fields["semantic_operation"] for _, fields in items}
        if unknown:
            raise SystemExit(f"not spec operations of {args.package}/{args.target}: "
                             + ", ".join(sorted(unknown)))
        items = [item for item in items if item[1]["semantic_operation"] in args.only]
    records = []
    for file_name, fields in items:
        built = args.built / file_name
        if not built.exists():
            raise SystemExit(f"missing build output {built}")
        info = provenance(built)
        shutil.copyfile(built, args.output / file_name)
        record = {
            "file": file_name,
            "sha256": sha256(built),
            "bytes": built.stat().st_size,
            "semantic_operation": fields["semantic_operation"],
            "architecture": args.architecture[0],
            "sm_target": args.target,
            "dtype": "any",
            "tensor_parallel_size": args.tensor_parallel_size,
            "forward_mode": "any",
            "selectors": dict(fields["selectors"], abi_family=fields["abi_family"]),
            # Filled by update_record below, as for a refreshed or built
            # package, so every writer records the same provenance schema.
            "source_sha256": None,
            "provenance": None,
        }
        if fields["abi_family"] == "c10_dispatcher":
            record.update({
                "abi_kind": "c10_dispatcher",
                "symbol": fields["entrypoints"][0],
                "entrypoints": fields["entrypoints"],
                "argument_layout": ["c10_schema"],
                "grid_rule": "module_managed",
                "block_rule": "module_managed",
                "workspace_rule": "caller",
                "instantiation_sha256": None,
                "instantiation_arguments": [],
                "threads_per_block": 0,
                "cluster_size": 1,
            })
        else:
            exports = tvm_ffi_exports(built)
            if not exports:
                raise SystemExit(f"{built} exports no TVM-FFI functions")
            record.update({
                "abi_kind": "tvm_ffi_safe_call",
                "symbol": exports[0],
                "entrypoints": exports,
                "argument_layout": ["tvm_ffi_packed"],
                "grid_rule": "module",
                "block_rule": "module",
                "workspace_rule": "caller",
                "instantiation_sha256": None,
                "instantiation_arguments": [],
                "threads_per_block": 0,
                "cluster_size": 1,
            })
        records.append(update_record(record, built, info, record["sha256"]))
    data_files = []
    for item in args.data:
        name, _, path = item.partition("=")
        source = Path(path)
        shutil.copyfile(source, args.output / name)
        data_files.append({"name": Path(name).stem, "file": name,
                           "sha256": sha256(source), "bytes": source.stat().st_size})
    if existing is not None:
        replaced = {r["file"] for r in records} | {r["semantic_operation"] for r in records}
        records += [r for r in existing["kernels"]
                    if r["file"] not in replaced and r["semantic_operation"] not in replaced]
        names = {d["name"] for d in data_files}
        data_files = [d for d in existing.get("data_files", []) if d["name"] not in names] + data_files
    records.sort(key=lambda r: r["file"])
    data_files.sort(key=lambda d: d["name"])
    manifest = {
        "format_version": 4,
        "manifest_id": args.manifest_id,
        "target": args.target,
        "upstream_sglang_commit": args.upstream_commit,
        "architectures": args.architecture,
        "kernels": records,
        "data_files": data_files,
    }
    if existing is not None:
        # Provenance fields (reference and qualification revisions) stay.
        manifest = {**existing, **manifest}
    # Triton, TileLang and CuTe DSL kernels are compiled at run time; no
    # package ships them (docs/ARCHITECTURE.md, Python-DSL kernels).
    manifest["triton_runtime_compile"] = True
    manifest["flashinfer_modules"] = (existing["flashinfer_modules"] if existing is not None
                                      else runtime_records(args.package, args.target))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{args.output}: {len(records)} records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
