#!/usr/bin/env python3
"""Export observed non-CuTe sidecar cache replies into a relocatable versioned bundle."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import tempfile
import subprocess

from package_layout import kernel_path

FORMAT = 2
FAMILIES = {"flashinfer", "flashinfer_cubin", "deep_gemm", "triton", "tilelang"}
ARTIFACT_FIELDS = {"path", "library", "cubin", "tvm_runtime"}
INSTALLABLE_LIBRARIES = ("libtorch", "libc10", "libnccl", "libcuda", "libtvm_", "libcute_dsl_runtime")
REPO = Path(__file__).resolve().parents[2]


class InstalledPackages:
    """Read wheel metadata without importing packages or executing Python extensions."""
    def __init__(self, roots=()):
        self.files = []
        self.distributions = {}
        for root in roots:
            root = Path(root).resolve(strict=True)
            for dist in importlib.metadata.distributions(path=[str(root)]):
                name = dist.metadata["Name"].lower().replace("_", "-")
                self.distributions[name] = dist.version
                metadata = next((f for f in dist.files or [] if str(f).endswith(".dist-info/METADATA")), None)
                if metadata is None:
                    continue
                for file in dist.files or []:
                    path = Path(dist.locate_file(file)).resolve()
                    if path.suffix not in {".so", ".cubin", ".fatbin"} or not path.is_file():
                        continue
                    if not path.is_relative_to(root):
                        raise ValueError("installed wheel file escapes root: " + str(path))
                    info = dict(path=path.relative_to(root).as_posix(), distribution=name,
                                version=dist.version, metadata=str(metadata),
                                metadata_sha256=sha(dist.locate_file(metadata)))
                    self.files.append((path, info))

    def reference(self, original, family, request):
        original = Path(original).resolve()
        for path, info in self.files:
            if path == original:
                return dict(info, sha256=sha(path))
        if family not in {"flashinfer", "flashinfer_cubin"}:
            if original.name.startswith(INSTALLABLE_LIBRARIES):
                raise ValueError("user-installed runtime must be referenced, not copied: " + str(original))
            return None
        from flashinfer_runtime import SPEC, recipe
        spec = json.loads(SPEC.read_text())
        version = spec["flashinfer_version"]
        if family == "flashinfer":
            entry, expected = recipe(spec, request["operation"], "sm" + str(request["arch"]))
            if request["recipe_sha256"] != expected:
                raise ValueError("FlashInfer recipe identity differs from pinned spec")
            # This tiny extraction from utils.py is not a wheel module.
            if entry.get("recipe") == "globaltimer":
                return None
            package = "flashinfer-jit-cache-sm" + spec["cuda_architectures"]["sm" + str(request["arch"])].replace(".", "")
            candidates = [(p, i) for p, i in self.files if i["distribution"] == package and
                          i["version"].split("+")[0] == version and p.name == entry["jit_name"] + ".so"]
            if len(candidates) == 1:
                path, info = candidates[0]
                symbols = {s.split()[-1] for s in subprocess.check_output(
                    ["nm", "-D", "--defined-only", str(path)], text=True).splitlines() if s.split()}
                if not set(entry["entrypoints"]) <= symbols:
                    raise ValueError("installed FlashInfer module is missing recipe symbols: " + str(path))
                return dict(info, sha256=sha(path))
        else:
            package = "flashinfer-cubin"
            candidates = [(p, i) for p, i in self.files if i["distribution"] == package and
                          i["version"] == version and p.name == Path(request["name"]).name and
                          sha(p) == request["sha256"]]
            if len(candidates) == 1:
                path, info = candidates[0]
                return dict(info, sha256=sha(path))
        if package not in self.distributions or self.distributions[package].split("+")[0] != version:
            raise ValueError("install " + package + "==" + version + " and pass --install-root before export")
        # The matching pinned vendor wheel is present and has no exact artifact.
        return None

    def resolve(self, reference):
        """Resolve a recorded dependency against explicit deployment roots."""
        for path, info in self.files:
            if all(info.get(k) == reference.get(k) for k in
                   ("distribution", "version", "metadata", "metadata_sha256", "path")):
                if sha(path) != reference["sha256"]:
                    raise ValueError("installed package artifact SHA-256 mismatch: " + str(path))
                return path
        raise ValueError("missing installed package " + reference["distribution"] + "==" + reference["version"])


def externalize_package(package_manifest, output, installed, replacements):
    """Make a package with dependency references instead of installable library bytes.

    Replacements are explicit FILE=INSTALLED_PATH pairs, verified against wheel
    metadata. Native ABI/preflight checks and the serving gate still apply.
    Deployment runs bind_package once to create local aliases, never an archive
    containing host-specific symlinks or copied vendor binaries.
    """
    source = Path(package_manifest).parent
    manifest = json.loads(Path(package_manifest).read_text())
    refs = {}
    # The output can be deployed anywhere: a kernel the source package shares
    # with its target's other packages is copied into it (package_layout.py).
    materialize = []
    remaining = dict(replacements)
    for artifact in manifest["kernels"]:
        if artifact.pop("shared", False) and artifact["file"] not in remaining:
            materialize.append(kernel_path(source, dict(artifact, shared=True)))
        if artifact["file"] not in remaining:
            continue
        path = Path(remaining.pop(artifact["file"])).resolve(strict=True)
        ref = installed.reference(path, "package", {})
        if ref is None:
            raise ValueError("package replacement is not owned by an installed wheel: " + str(path))
        if path.name == "libcute_dsl_runtime.so":
            raise ValueError("CuTe runtime is not a packaged kernel")
        refs[artifact["file"]] = ref
        artifact["sha256"] = ref["sha256"]
        artifact["bytes"] = path.stat().st_size
        artifact["provenance"] = dict(producer="user-installed wheel", installed_package=ref)
    if remaining:
        raise ValueError("unknown package replacement files: " + ", ".join(remaining))
    output = Path(output)
    if output.exists():
        raise ValueError("package output already exists: " + str(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=".package-"))
    try:
        for path in source.iterdir():
            if path.name in refs or path.name == "manifest.json":
                continue
            if path.is_dir():
                shutil.copytree(path, staging / path.name)
            else:
                shutil.copyfile(path, staging / path.name)
        for path in materialize:
            shutil.copyfile(path, staging / path.name)
        manifest["installed_files"] = refs
        write_atomic(staging / "manifest.json", manifest)
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return output / "manifest.json"


def bind_package(package_manifest, install_roots):
    """Deployment preparation: verify dependencies and create local file aliases."""
    installed = InstalledPackages(install_roots)
    root = Path(package_manifest).parent.resolve()
    manifest = json.loads(Path(package_manifest).read_text())
    for name, ref in manifest.get("installed_files", {}).items():
        if Path(name).name != name:
            raise ValueError("invalid installed package alias " + name)
        path = installed.resolve(ref)
        artifact = next(x for x in manifest["kernels"] if x["file"] == name)
        if artifact["sha256"] != ref["sha256"] or artifact["bytes"] != path.stat().st_size:
            raise ValueError("installed package manifest mismatch " + name)
        alias = root / name
        if alias.is_symlink():
            alias.unlink()
        elif alias.exists():
            raise ValueError("refusing to replace a package file: " + str(alias))
        alias.symlink_to(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Explicit parent: never use the operating system's temporary directory.
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".record-")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(data, stream, sort_keys=True, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        if Path(name).exists():
            Path(name).unlink()


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def family_of(request):
    return request.get("type", "triton")


def record_reply(directory, request, reply):
    """Opt-in warmup index. Only sidecar outputs that may be distributed enter it."""
    family = family_of(request)
    if family == "cute_dsl":
        return
    if family not in FAMILIES:
        raise ValueError("unsupported bundle family: " + family)
    identity = request["bundle_identity"]
    package = request["bundle_package"]
    if not valid_sha(package):
        raise ValueError("bundle recording requires a package manifest SHA-256")
    parsed = json.loads(identity)
    if family_of(parsed) != family or parsed["arch"] != request["arch"]:
        raise ValueError("bundle request identity mismatch")
    files = {}
    for field in ARTIFACT_FIELDS:
        if not reply.get(field):
            continue
        path = Path(reply[field]).resolve(strict=True)
        if path.name == "libcute_dsl_runtime.so":
            raise ValueError("CuTe DSL runtime must never be exported")
        files[field] = {"path": str(path), "sha256": sha(path)}
    if not files or reply.get("cute_dsl_runtime"):
        raise ValueError("invalid non-CuTe bundle reply")
    provenance = reply.get("provenance")
    if not provenance:
        raise ValueError("cache entry has no compiler/release/source provenance; rebuild it")
    key = digest(identity)
    record = dict(key=key, identity=identity, family=family, package_sha256=package,
                  arch=request["arch"], reply=reply, files=files, provenance=provenance)
    path = Path(directory) / package / ("sm" + str(request["arch"])) / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            previous = json.loads(path.read_text())
            if previous["files"] != files or previous["provenance"] != provenance:
                raise ValueError("conflicting bundle producer for key=" + key + "; use a fresh record directory")
        write_atomic(path, record)


def validate_bundle(root):
    """CPU validation shared by export and the license inventory generator."""
    root = Path(root).resolve()
    manifest = json.loads((root / "bundle.json").read_text())
    if manifest["format"] != FORMAT or not valid_sha(manifest["package_sha256"]):
        raise ValueError("unsupported bundle format/package")
    if sha(root / "package-manifest.json") != manifest["package_sha256"]:
        raise ValueError("bundle package manifest SHA-256 mismatch")
    keys = set()
    for entry in manifest["entries"]:
        key = entry["key"]
        request = json.loads(entry["identity"])
        if (key in keys or digest(entry["identity"]) != key or
            entry["family"] not in FAMILIES or family_of(request) != entry["family"] or
            request["arch"] != manifest["arch"] or not entry["provenance"] or not entry["licenses"]):
            raise ValueError("invalid bundle entry " + key)
        keys.add(key)
        if not entry["files"] or entry["reply"].get("cute_dsl_runtime"):
            raise ValueError("invalid/CuTe bundle reply " + key)
        for field in ARTIFACT_FIELDS:
            if entry["reply"].get(field) and field not in entry["files"]:
                raise ValueError("unverified bundle reply path " + field)
        for field, file in entry["files"].items():
            if field not in ARTIFACT_FIELDS:
                raise ValueError("unknown bundle artifact field " + field)
            if "distribution" in file:
                if (not file["version"] or not valid_sha(file["sha256"]) or
                    not valid_sha(file["metadata_sha256"]) or
                    any(Path(file[k]).is_absolute() or ".." in Path(file[k]).parts for k in ("path", "metadata"))):
                    raise ValueError("invalid installed package reference")
                continue
            path = (root / file["path"]).resolve(strict=True)
            if (Path(file["path"]).is_absolute() or not path.is_relative_to(root) or
                path.name == "libcute_dsl_runtime.so" or sha(path) != file["sha256"]):
                raise ValueError("invalid bundle artifact " + file["path"])
        for file in entry["licenses"]:
            path = (root / file["path"]).resolve(strict=True)
            if not path.is_relative_to(root) or sha(path) != file["sha256"]:
                raise ValueError("invalid bundle license " + file["path"])
    return manifest


def export_bundle(records, package_manifest, arch, output, install_roots=(),
                  package_output=None, replacements=()):
    from license_inventory import bundle_license_names
    recorded_package = sha(package_manifest)
    installed = InstalledPackages(install_roots)
    if package_output is not None:
        package_manifest = externalize_package(package_manifest, package_output, installed, dict(replacements))
    elif replacements:
        raise ValueError("--package-reference requires --package-output")
    package = sha(package_manifest)
    # One immutable version per package manifest hash and device architecture.
    source = Path(records) / recorded_package / ("sm" + str(arch))
    destination = Path(output) / package / ("sm" + str(arch))
    if destination.exists():
        raise ValueError("bundle already exists: " + str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=destination.parent, prefix=".export-"))
    try:
        entries = []
        for path in sorted(source.glob("*.json")):
            record = json.loads(path.read_text())
            if record["package_sha256"] != recorded_package or record["arch"] != arch:
                raise ValueError("record package/architecture mismatch")
            family = record["family"]
            if family not in FAMILIES:
                raise ValueError("forbidden bundle family " + family)
            entry = {k: record[k] for k in ("key", "identity", "family", "provenance")}
            entry["reply"] = {k: v for k, v in record["reply"].items()
                              if k not in {"id", "ok", "seconds", "cached", "provenance"}}
            entry["files"] = {}
            for field, file in record["files"].items():
                if field not in ARTIFACT_FIELDS:
                    raise ValueError("unknown bundle artifact field " + field)
                original = Path(file["path"])
                if original.name == "libcute_dsl_runtime.so" or sha(original) != file["sha256"]:
                    raise ValueError("cache artifact changed or forbidden: " + str(original))
                reference = installed.reference(original, family, json.loads(record["identity"]))
                if reference:
                    entry["files"][field] = reference
                    entry["reply"][field] = reference["path"]
                    entry.setdefault("installed_providers", {})[field] = dict(
                        distribution=reference["distribution"], version=reference["version"],
                        sha256=reference["sha256"], metadata_sha256=reference["metadata_sha256"])
                    if family == "flashinfer":
                        entry["reply"]["sha256"] = reference["sha256"]
                    continue
                # Content address, preserve filename/extension for SONAME and dlopen.
                relative = Path("files") / file["sha256"] / original.name
                target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, target)
                entry["files"][field] = dict(path=relative.as_posix(), sha256=file["sha256"])
                entry["reply"][field] = relative.as_posix()
            entry["licenses"] = []
            for name in bundle_license_names(entry):
                relative = Path("licenses") / name
                target = staging / relative
                target.parent.mkdir(exist_ok=True)
                shutil.copyfile(REPO / "kernels" / relative, target)
                entry["licenses"].append(dict(path=relative.as_posix(), sha256=sha(target)))
            entries.append(entry)
        if not entries:
            raise ValueError("no recorded entries; warm up with --kernel-bundle-record-dir first")
        shutil.copyfile(package_manifest, staging / "package-manifest.json")
        shutil.copyfile(REPO / "kernels/THIRD_PARTY_NOTICES.md", staging / "THIRD_PARTY_NOTICES.md")
        write_atomic(staging / "bundle.json", dict(format=FORMAT, package_sha256=package,
                     arch=arch, entries=entries))
        validate_bundle(staging)
        from license_inventory import bundle_inventory
        (staging / "LICENSE_INVENTORY.md").write_text(bundle_inventory(staging))
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--package-manifest", type=Path)
    parser.add_argument("--arch", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--install-root", type=Path, action="append", default=[],
                        help="wheel site-packages directory (repeat for separate installs)")
    parser.add_argument("--package-output", type=Path,
                        help="write a package with installed-file references, omitting those binaries")
    parser.add_argument("--package-reference", action="append", default=[], metavar="FILE=INSTALLED_PATH")
    parser.add_argument("--bind-package", type=Path, metavar="MANIFEST",
                        help="deployment preparation: bind an exported package to verified local installs")
    args = parser.parse_args()
    if args.bind_package:
        bind_package(args.bind_package, args.install_root)
        return
    if any(x is None for x in (args.records, args.package_manifest, args.arch, args.output)):
        parser.error("export requires --records, --package-manifest, --arch and --output")
    replacements = [item.split("=", 1) for item in args.package_reference]
    if any(len(item) != 2 for item in replacements):
        parser.error("--package-reference requires FILE=INSTALLED_PATH")
    print(export_bundle(args.records, args.package_manifest, args.arch, args.output,
                        args.install_root, args.package_output, replacements))


if __name__ == "__main__":
    main()
