"""Where a kernel package's files are (KernelManifest::kernel_path in C++).

A target's packages are directories <target>/<package>/, each with its
manifest.json and data files. A kernel record's file is
<target>/<package>/<file>, unless the record is "shared": true; then it is
stored once for every package of the target, in
<target>/_shared/<sha256>/<file>. Size and SHA-256 checks are the same either
way. The layout uses only plain files, so archives that keep neither symlinks
nor hard links (npm) keep it.
"""

from __future__ import annotations

import re
from pathlib import Path

SHARED_DIRECTORY = "_shared"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def shared_kernel_path(target_directory: Path, sha256: str, file: str) -> Path:
    if not _SHA256.fullmatch(sha256) or Path(file).name != file:
        raise ValueError(f"invalid shared kernel record: {file} {sha256}")
    return target_directory / SHARED_DIRECTORY / sha256 / file


def kernel_path(package_directory: Path, record: dict) -> Path:
    """The kernel file of a manifest record of the package in package_directory."""
    if record.get("shared"):
        return shared_kernel_path(Path(package_directory) / "..", record["sha256"], record["file"])
    return Path(package_directory) / record["file"]


def take_shared_kernels(package_directory: Path, records: list[dict]) -> dict[str, Path]:
    """For a copy of the package that will live outside its target directory.

    Removes "shared" from the records and returns {file: stored file} for the
    kernels it was set on; the caller copies each into the copy of the package,
    where the records now point.
    """
    shared = {}
    for record in records:
        if record.get("shared"):
            shared[record["file"]] = kernel_path(package_directory, record)
        record.pop("shared", None)
    return shared
