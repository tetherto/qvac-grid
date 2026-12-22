#!/usr/bin/env python3
"""Build kernel packages from their committed templates and the AOT build.

A package template, kernels/packages/<target>/<package>/, holds the package's
manifest.json and the recorded data files (tuning.json, serving.json). The
manifest lists every kernel file with the SHA-256 and size of the validated
build. This tool writes the package the server loads:

* every kernel file the template lists is copied from --built (the AOT output
  directory, <build>/aot/<target>); a missing file, or one without its
  .provenance.json sidecar, fails the run and is named;
* each kernel record is rewritten for the rebuilt file: SHA-256, size,
  provenance, source and instantiation digests (refresh_package.update_record);
  the rest of the record (ABI, selectors, launch metadata) is the template's;
* data files are copied from the template, whose records must match them, or
  generated: custom_all_reduce_v2.json comes from the SGLang source tree
  (--sglang-source, through tools/aot/custom_all_reduce_v2_config.py);
* the output manifest records the template it came from
  ("package_template": name and manifest SHA-256).

Spec entries the template does not list are not packaged: the template is
authoritative. Files that differ from the validated hashes are reported as
warnings, since a build with another toolchain or path is expected to differ
(kernels/BUILD.md, Reproducible builds); --require-identical turns them into
a failure.

--template is either one package template (a directory with manifest.json)
or a target directory of templates (kernels/packages/<target>); in the second
case --output is the target's package root, every template is built into
<output>/<package>, and package directories without a template are removed.

In the second case a kernel file that several templates list is written once,
to <output>/_shared/<sha256>/<file>, and its records say "shared": true
(tools/aot/package_layout.py); the packages then carry only their own kernels.
Every package of a target comes from the same --built directory, so one file
name is one file. A single-package build is self-contained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import custom_all_reduce_v2_config  # noqa: E402
from package_layout import SHARED_DIRECTORY, shared_kernel_path  # noqa: E402
from refresh_package import sha256_file, update_record  # noqa: E402


class PackageError(Exception):
    """A package cannot be built as its template describes."""


def _custom_all_reduce_v2(sglang_source: Path, target: str) -> bytes:
    table = custom_all_reduce_v2_config.build_table(sglang_source, target)
    return (json.dumps(table, indent=2) + "\n").encode()


# Data files generated from source rather than recorded on a GPU.
GENERATED_DATA = {"custom_all_reduce_v2.json": _custom_all_reduce_v2}


def _write_if_different(path: Path, data: bytes) -> None:
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def _copy_if_different(source: Path, destination: Path, digest: str) -> None:
    if not destination.is_file() or sha256_file(destination) != digest:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def _difference(name: str, record: dict, digest: str, size: int) -> str | None:
    if record["sha256"] == digest and record["bytes"] == size:
        return None
    return (f"{name}: sha256 {record['sha256'][:16]} -> {digest[:16]}, "
            f"{record['bytes']} -> {size} bytes")


def build_package(template: Path, built: Path, output: Path,
                  sglang_source: Path | None,
                  upstream_revision: str | None = None,
                  shared: frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    """Writes one package; returns its name and the files that differ from
    the template's validated hashes. Kernel files named in `shared` go to the
    target's shared directory (output's parent) instead of the package."""
    manifest_bytes = (template / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    name = f"{template.resolve().parent.name}/{template.resolve().name}"
    target = manifest["target"]
    revision = upstream_revision or manifest.get("upstream_sglang_commit")
    if not revision or manifest.get("upstream_sglang_commit") != revision:
        raise PackageError(f"{name}: template upstream revision "
                           f"{manifest.get('upstream_sglang_commit')} does not match "
                           f"the runtime build revision {revision}; prepare a matching "
                           "template with target_profile.py before packaging")

    missing = []
    for record in manifest["kernels"]:
        if "flashinfer" in record["file"].lower():
            raise PackageError(f"{name}: FlashInfer binaries must not be packaged: "
                               f"{record['file']}")
        built_file = built / record["file"]
        if not built_file.is_file():
            missing.append(record["file"])
        elif not built_file.with_name(built_file.name + ".provenance.json").is_file():
            missing.append(record["file"] + ".provenance.json")
    if missing:
        raise PackageError(f"{name}: {len(missing)} file(s) the template lists are not in "
                           f"{built}:\n  " + "\n  ".join(missing))

    # Validate all receipts before touching an existing output package. Historical
    # templates must be prepared with matching recipes, not silently restamped.
    provenances = {}
    for record in manifest["kernels"]:
        source = built / record["file"]
        provenance = json.loads(source.with_name(source.name + ".provenance.json").read_text())
        kernel_revision = provenance.get("dependencies", {}).get("sglang")
        if kernel_revision is not None and kernel_revision != revision:
            raise PackageError(f"{name}: {source.name} was built from SGLang "
                               f"{kernel_revision}, expected {revision}")
        provenances[record["file"]] = provenance

    output.mkdir(parents=True, exist_ok=True)
    differences: list[str] = []
    kernels = []
    for record in manifest["kernels"]:
        source = built / record["file"]
        provenance = provenances[record["file"]]
        digest = sha256_file(source)
        if (diff := _difference(record["file"], record, digest, source.stat().st_size)):
            differences.append(diff)
        result_record = update_record(record, source, provenance, digest)
        result_record.pop("shared", None)
        if record["file"] in shared:
            _copy_if_different(source, shared_kernel_path(output.parent, digest, record["file"]),
                               digest)
            result_record["shared"] = True
        else:
            _copy_if_different(source, output / record["file"], digest)
        kernels.append(result_record)

    data_files = []
    for record in manifest.get("data_files", []):
        file_name = record["file"]
        recorded = template / file_name
        if recorded.is_file():
            data = recorded.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if _difference(file_name, record, digest, len(data)):
                raise PackageError(f"{name}: template record of {file_name} does not match "
                                   f"{recorded}")
        elif file_name in GENERATED_DATA:
            if sglang_source is None:
                raise PackageError(f"{name}: {file_name} is generated from the pinned SGLang "
                                   "source; pass --sglang-source")
            data = GENERATED_DATA[file_name](sglang_source, target)
            digest = hashlib.sha256(data).hexdigest()
            if (diff := _difference(file_name, record, digest, len(data))):
                differences.append(diff)
        else:
            raise PackageError(f"{name}: data file {file_name} is neither in the template "
                               "nor generated")
        _write_if_different(output / file_name, data)
        data_files.append(dict(record, sha256=digest, bytes=len(data)))

    result = dict(manifest)
    result["upstream_sglang_commit"] = revision
    result["kernels"] = kernels
    if "data_files" in manifest:
        result["data_files"] = data_files
    result["package_template"] = {
        "name": name,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }
    _write_if_different(output / "manifest.json",
                        (json.dumps(result, indent=2) + "\n").encode())

    # The output directory belongs to this package: drop anything else.
    keep = ({"manifest.json"} | {r["file"] for r in kernels if not r.get("shared")}
            | {d["file"] for d in data_files})
    for path in output.iterdir():
        if path.name not in keep:
            shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
            print(f"{name}: removed stale {path.name}")
    print(f"{name}: {len(kernels)} kernel(s) ({sum(1 for r in kernels if r.get('shared'))} "
          f"shared), {len(data_files)} data file(s) -> {output}")
    return name, differences


def shared_kernel_files(templates: list[Path]) -> frozenset[str]:
    """Kernel files that more than one of a target's templates lists."""
    counts: dict[str, int] = {}
    for template in templates:
        for record in json.loads((template / "manifest.json").read_text())["kernels"]:
            counts[record["file"]] = counts.get(record["file"], 0) + 1
    return frozenset(name for name, count in counts.items() if count > 1)


def prune_shared(output: Path) -> None:
    """Removes shared kernel files that no package manifest of output lists."""
    store = output / SHARED_DIRECTORY
    if not store.is_dir():
        return
    listed = set()
    for manifest in output.glob("*/manifest.json"):
        for record in json.loads(manifest.read_text())["kernels"]:
            if record.get("shared"):
                listed.add(shared_kernel_path(output, record["sha256"], record["file"]))
    for path in sorted(store.rglob("*"), reverse=True):
        if path.is_file() and path not in listed:
            path.unlink()
            print(f"removed stale {path.relative_to(output)}")
        elif path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    if not any(store.iterdir()):
        store.rmdir()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template", type=Path, required=True,
                        help="package template, or a target directory of templates")
    parser.add_argument("--built", type=Path, required=True,
                        help="AOT output directory (<build>/aot/<target>)")
    parser.add_argument("--output", type=Path, required=True,
                        help="package directory, or the target's package root")
    parser.add_argument("--sglang-source", type=Path,
                        help="pinned SGLang source tree, for generated data files")
    parser.add_argument("--upstream-revision",
                        help="runtime's pinned SGLang revision; must match template and kernel receipts")
    parser.add_argument("--require-identical", action="store_true",
                        help="fail if a file differs from the template's validated hash")
    args = parser.parse_args()

    shared: frozenset[str] = frozenset()
    if (args.template / "manifest.json").is_file():
        jobs = [(args.template, args.output)]
    else:
        templates = sorted(p.parent for p in args.template.glob("*/manifest.json"))
        if not templates:
            print(f"error: no package templates in {args.template}", file=sys.stderr)
            return 1
        jobs = [(t, args.output / t.name) for t in templates]
        shared = shared_kernel_files(templates)
        names = {t.name for t in templates} | {SHARED_DIRECTORY}
        if args.output.is_dir():
            for path in args.output.iterdir():
                if path.name not in names:
                    shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
                    print(f"removed stale {path}")

    failed = False
    for template, output in jobs:
        try:
            name, differences = build_package(template, args.built, output, args.sglang_source,
                                              args.upstream_revision, shared)
        except PackageError as error:
            print(f"error: {error}", file=sys.stderr)
            failed = True
            continue
        level = "error" if args.require_identical else "warning"
        for diff in differences:
            print(f"{level}: {name}: {diff}")
        if differences:
            print(f"{level}: {name}: {len(differences)} file(s) differ from the validated "
                  "package; they are not validated on hardware")
            failed |= args.require_identical
        else:
            print(f"{name}: identical to the validated package")
    if not (args.template / "manifest.json").is_file():
        # Packages that failed keep their previous manifest and its shared files.
        prune_shared(args.output)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
