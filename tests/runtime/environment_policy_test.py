#!/usr/bin/env python3
"""Every environment variable the runtime names is classified.

AGENTS.md: user-facing behaviour is set with server flags;
environment variables locate files or aid debugging, and a debugging
variable must not change results. tests/runtime/environment_variables.json
lists each QVAC_GRID_* / SGLANG_* name in src/ and include/ (and each other
name read with getenv) with its category. This fails on a name that is not
listed, a listed name the code no longer uses, or a malformed entry.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = Path(__file__).with_name("environment_variables.json")
PREFIXED = re.compile(r'"((?:QVAC_GRID|SGLANG)_[A-Z0-9_]+)"')
GETENV = re.compile(r'getenv\(\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*\)')
# Standard variables the runtime reads to locate files and devices.
STANDARD = {"CUDA_VISIBLE_DEVICES", "HOME", "LD_LIBRARY_PATH", "XDG_CACHE_HOME"}


def used_names() -> dict[str, list[str]]:
    used: dict[str, list[str]] = {}
    for directory in ("src", "include"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.suffix not in {".cpp", ".h", ".hpp", ".cuh", ".cu"}:
                continue
            text = path.read_text(errors="replace")
            for name in set(PREFIXED.findall(text)) | set(GETENV.findall(text)):
                used.setdefault(name, []).append(str(path.relative_to(ROOT)))
    return used


def main() -> int:
    policy = json.loads(POLICY.read_text())
    categories = policy["categories"]
    variables = policy["variables"]
    used = used_names()
    failures = []
    for name, files in sorted(used.items()):
        if name in STANDARD:
            continue
        if name not in variables:
            failures.append(f"{name} ({', '.join(files)}) is not classified in {POLICY.name}")
    for name, entry in sorted(variables.items()):
        if name not in used:
            failures.append(f"{name} is listed but no longer named in src/ or include/")
        if entry.get("category") not in categories:
            failures.append(f"{name}: unknown category {entry.get('category')!r}")
        if not entry.get("note"):
            failures.append(f"{name}: missing note")
    for failure in failures:
        print("FAIL", failure)
    counts: dict[str, int] = {}
    for entry in variables.values():
        counts[entry["category"]] = counts.get(entry["category"], 0) + 1
    print("environment variables:",
          ", ".join(f"{category} {counts.get(category, 0)}" for category in categories))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
