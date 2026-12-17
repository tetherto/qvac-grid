#!/usr/bin/env python3
"""Native batch-invariant operators against SGLang.

  batch_invariant_differential.py <sglang venv> <smoke binary> <generator> <manifest> <device>

Writes the reference fixture with tools/upstream_reference/batch_invariant_fixture.py
(run with the given virtualenv's Python) and runs
qvac_grid_batch_invariant_smoke on it.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, smoke, generator, manifest, device = sys.argv[1:6]
    root = os.environ.get("QVAC_GRID_TEST_OUTPUT_ROOT", os.getcwd())
    os.makedirs(root, exist_ok=True)
    scratch = tempfile.mkdtemp(prefix="batch-invariant-", dir=root)
    print(f"evidence={scratch}", flush=True)
    fixture = os.path.join(scratch, "batch_invariant.safetensors")
    subprocess.run([os.path.join(venv, "bin", "python"), "-W", "ignore", generator,
                    fixture, "--device", device], check=True)
    return subprocess.run([smoke, manifest, device, fixture]).returncode


if __name__ == "__main__":
    sys.exit(main())
