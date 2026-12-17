#!/usr/bin/env python3
"""A native DeepSeek replay binary against an SGLang fixture.

  deepseek_fixture_differential.py <sglang venv> <replay binary> <generator>
      <manifest> <artifact dir> <device>

Writes the reference fixture with <generator> (a tools/upstream_reference script,
run with the given virtualenv's Python) and runs the replay binary on it:
<replay> <manifest> <artifact dir> <device> <fixture>.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, replay, generator, manifest, artifacts, device = sys.argv[1:7]
    root = os.environ.get("QVAC_GRID_TEST_OUTPUT_ROOT", os.getcwd())
    os.makedirs(root, exist_ok=True)
    name = os.path.splitext(os.path.basename(generator))[0]
    scratch = tempfile.mkdtemp(prefix=name + "-", dir=root)
    print(f"evidence={scratch}", flush=True)
    fixture = os.path.join(scratch, name + ".safetensors")
    subprocess.run([os.path.join(venv, "bin", "python"), "-W", "ignore", generator,
                    fixture, "--device", device], check=True)
    return subprocess.run([replay, manifest, artifacts, device, fixture]).returncode


if __name__ == "__main__":
    sys.exit(main())
