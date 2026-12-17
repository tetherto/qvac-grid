#!/usr/bin/env python3
"""The compile sidecar's generated kernel package key covers the SGLang source.

tools/aot/triton_compile_sidecar.kernel_package_key names the cached
python_kernels-<key> package. It must change with the content of the source
files the extractor reads (a patched or different tree), including modules
reached through imports, and must not change with the tree's location. On a
synthetic source tree and module spec; no Triton, real source tree or GPU is
needed.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "aot"))

import triton_compile_sidecar  # noqa: E402

KERNEL = """import triton
import triton.language as tl
from sglang.kernels.helpers import BLOCK


@triton.jit
def _compact_kv(src, dst, n):
    tl.store(dst + tl.arange(0, BLOCK), tl.load(src + tl.arange(0, BLOCK)))
"""
HELPERS = "BLOCK = 128\n"


def tree(base: Path, kernel: str = KERNEL, helpers: str = HELPERS) -> Path:
    package = base / "python" / "sglang" / "kernels"
    package.mkdir(parents=True)
    (package / "compact.py").write_text(kernel)
    (package / "helpers.py").write_text(helpers)
    return base


def main() -> int:
    failures = []
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        spec = work / "spec.json"
        spec.write_text(json.dumps({"modules": [
            {"module": "sglang.kernels.compact", "kernels": ["_compact_kv"]}]}))

        def key(root: Path) -> str:
            return triton_compile_sidecar.kernel_package_key(root, spec)

        base = key(tree(work / "a"))
        if key(tree(work / "b")) != base:
            failures.append("identical source at another location changed the key")
        if key(work / "a") != base:
            failures.append("the key of one tree is not stable")
        patched = KERNEL.replace("(src, dst, n)", "(src, dst, n, page)")
        if key(tree(work / "patched", kernel=patched)) == base:
            failures.append("a patched kernel source kept the key")
        if key(tree(work / "helper", helpers="BLOCK = 64\n")) == base:
            failures.append("a patched imported module kept the key")
        # A file the extractor does not read leaves the key alone.
        unrelated = tree(work / "unrelated")
        (unrelated / "python" / "sglang" / "kernels" / "other.py").write_text("X = 1\n")
        if key(unrelated) != base:
            failures.append("a file the extractor does not read changed the key")

        # Nor is a package reused across module spec changes.
        other_spec = work / "other_spec.json"
        other_spec.write_text(json.dumps({"modules": [
            {"module": "sglang.kernels.compact", "kernels": ["_compact_kv"]}],
            "overrides": {}}))
        if triton_compile_sidecar.kernel_package_key(work / "a", other_spec) == base:
            failures.append("a different module spec kept the key")

    for failure in failures:
        print(f"FAIL: {failure}")
    print("kernel_package_key: " + ("FAIL" if failures else "PASS"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
