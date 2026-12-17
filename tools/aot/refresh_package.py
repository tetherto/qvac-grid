#!/usr/bin/env python3
"""Record from-source AOT kernel builds in package manifests.

Build outputs live in the AOT output directory (``build/aot/<target>``), each
next to a ``<file>.provenance.json`` sidecar written by its build step. For
every package directory under ``--packages`` that contains a manifest.json,
this tool:

* rewrites only the affected manifest records: file name, sha256, bytes,
  provenance, and for format v3+ records the source/instantiation digests;
* copies each built file whose name (or the legacy name it replaces) is
  referenced by that manifest into the package directory, and deletes a
  replaced legacy file once no record references it, unless
  ``--records-only`` is given.

``qvac_grid_refresh_packages`` runs it with ``--records-only`` on the package
templates (kernels/packages/<target>) to record a validated build's hashes;
``--data-from`` (the built packages, ``<build>/artifacts/<target>``) also
updates the records of data files the templates do not hold, which
tools/aot/build_package.py generates.

Records are rewritten in place, so the rest of a hand-formatted manifest is
left byte-for-byte unchanged. The runtime keeps verifying size and SHA-256
before loading (src/model_loader/kernel_manifest.cpp).
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import sys
from pathlib import Path

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_digest(provenance: dict) -> str:
    """Digest over the kernel sources that produced an artifact."""
    if "sources_sha256" in provenance:
        return provenance["sources_sha256"]
    lines = sorted(f"{s['path']}:{s['sha256']}" for s in provenance["sources"])
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def instantiation_digest(provenance: dict) -> str:
    """Digest over everything besides sources that determines the binary."""
    material = {
        key: provenance.get(key)
        for key in ("component", "cuda_compiler", "cxx_compiler",
                    "dependencies", "cuda_flags")
    }
    return hashlib.sha256(
        json.dumps(material, sort_keys=True).encode()).hexdigest()


def record_span(text: str, file_name: str, start: int = 0) -> tuple[int, int] | None:
    """Locate the JSON object whose "file" field equals file_name."""
    needle = f'"file": {json.dumps(file_name)}'
    at = text.find(needle, start)
    if at < 0:
        return None
    depth = 0
    begin = at
    while begin >= 0:
        if text[begin] == "}":
            depth += 1
        elif text[begin] == "{":
            if depth == 0:
                break
            depth -= 1
        begin -= 1
    depth = 0
    end = at
    while end < len(text):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            if depth == 0:
                return begin, end + 1
            depth -= 1
        end += 1
    raise ValueError(f"unbalanced record for {file_name}")


def render_record(record: dict, indent: int) -> str:
    body = json.dumps(record, indent=2)
    pad = " " * indent
    return body.replace("\n", "\n" + pad)


def update_record(record: dict, built: Path, provenance: dict,
                  digest: str) -> dict:
    record = dict(record)
    sources = source_digest(provenance)
    record["file"] = built.name
    record["sha256"] = digest
    record["bytes"] = built.stat().st_size
    record["provenance"] = {
        "producer": provenance["producer"],
        "component": provenance["component"],
        "cuda_compiler": provenance["cuda_compiler"],
        "cxx_compiler": provenance["cxx_compiler"],
        "dependencies": provenance["dependencies"],
        "kernel_sources_sha256": sources,
    }
    if "abi_kind" in record:
        record["source_sha256"] = sources
        record["instantiation_sha256"] = instantiation_digest(provenance)
        selectors = dict(record.get("selectors", {}))
        # The cache key names the specialization, not the file: keep its leaf
        # and point the rest at the rebuilt file and its sources.
        if "cache_key" in selectors and not provenance.get("keep_selectors"):
            leaf = selectors["cache_key"].rsplit("/", 1)[-1]
            selectors["cache_key"] = f"{built.stem}/{sources[:16]}/{leaf}"
        record["selectors"] = selectors
    else:
        record["source"] = provenance["component"]
        if "symbols" in provenance:
            record["symbols"] = provenance["symbols"]
        record["format"] = "ELF shared object built from pinned source archives"
    return record


def replace_record(text: str, file_name: str, record: dict) -> str:
    span = record_span(text, file_name)
    if span is None:
        raise ValueError(f"record for {file_name} not found")
    begin, end = span
    indent = begin - (text.rfind("\n", 0, begin) + 1)
    return text[:begin] + render_record(record, indent) + text[end:]


def refresh_data_records(package: Path, data_dir: Path, dry_run: bool) -> int:
    """Updates the records of generated data files (absent from the package
    directory) from the built package in data_dir."""
    manifest_path = package / "manifest.json"
    text = manifest_path.read_text()
    changed = 0
    for record in json.loads(text).get("data_files", []):
        if (package / record["file"]).exists():
            continue
        built = data_dir / record["file"]
        if not built.is_file():
            raise FileNotFoundError(f"{built}: generated data file not built")
        digest, size = sha256_file(built), built.stat().st_size
        if (digest, size) == (record["sha256"], record["bytes"]):
            continue
        text = replace_record(text, record["file"], dict(record, sha256=digest, bytes=size))
        changed += 1
        print(f"{package.name}: {record['file']} (sha256 {digest[:12]})")
    if changed and not dry_run:
        json.loads(text)
        manifest_path.write_text(text)
    return changed


def refresh_package(package: Path, built_dir: Path, dry_run: bool,
                    records_only: bool = False) -> int:
    manifest_path = package / "manifest.json"
    text = manifest_path.read_text()
    manifest = json.loads(text)
    names = {kernel["file"] for kernel in manifest["kernels"]}
    changed = 0
    replaced: set[str] = set()
    for built in sorted(built_dir.iterdir()):
        if "flashinfer" in built.name.lower():
            continue  # FlashInfer binaries belong exclusively in the runtime cache.
        if built.name.endswith(".json") or not built.is_file():
            continue
        sidecar = built.with_name(built.name + ".provenance.json")
        if not sidecar.exists():
            raise FileNotFoundError(f"{built} has no provenance sidecar")
        provenance = json.loads(sidecar.read_text())
        patterns = [built.name] + provenance.get("legacy_files", [])
        targets = sorted(n for n in names
                         if any(fnmatch.fnmatch(n, p) for p in patterns))
        if not targets:
            continue
        if len(targets) > 1 and built.name not in targets:
            raise ValueError(f"{package.name}: {built.name} matches several "
                             f"legacy files: {targets}")
        digest = sha256_file(built)
        for old_name in targets:
            records = [k for k in manifest["kernels"] if k["file"] == old_name]
            search = 0
            for record in records:
                span = record_span(text, old_name, search)
                if span is None:
                    raise ValueError(f"{manifest_path}: record for {old_name} not found")
                begin, end = span
                line_start = text.rfind("\n", 0, begin) + 1
                indent = begin - line_start
                replacement = render_record(
                    update_record(record, built, provenance, digest), indent)
                text = text[:begin] + replacement + text[end:]
                search = begin + len(replacement)
                changed += 1
            replaced.add(old_name)
            print(f"{package.name}: {old_name} -> {built.name} "
                  f"({len(records)} record(s), sha256 {digest[:12]})")
        if not dry_run and not records_only:
            shutil.copyfile(built, package / built.name)
    if changed and not dry_run:
        json.loads(text)  # the rewritten manifest must still parse
        manifest_path.write_text(text)
    if changed and not dry_run and not records_only:
        remaining = {k["file"] for k in json.loads(text)["kernels"]}
        for stale in replaced - remaining:
            if (package / stale).exists():
                (package / stale).unlink()
                print(f"{package.name}: removed {stale}")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--built", type=Path, required=True,
                        help="AOT output directory (build/aot/<target>)")
    parser.add_argument("--packages", type=Path, required=True,
                        help="package root of one target (kernels/packages/<target>)")
    parser.add_argument("--records-only", action="store_true",
                        help="update manifest records only; copy no binaries")
    parser.add_argument("--data-from", type=Path,
                        help="built package root whose generated data files are recorded")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    packages = sorted(p.parent for p in args.packages.glob("*/manifest.json"))
    if not packages:
        print(f"no packages under {args.packages}", file=sys.stderr)
        return 1
    total = sum(refresh_package(p, args.built, args.dry_run, args.records_only)
                for p in packages)
    if args.data_from is not None:
        total += sum(refresh_data_records(p, args.data_from / p.name, args.dry_run)
                     for p in packages)
    print(f"updated {total} manifest record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
