#!/usr/bin/env python3
"""ModelOpt quantization config resolution and per-layer method selection
against SGLang.

  quant_method_selection_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/quant_method_selection_differential.py on
the CPU: FP8, NVFP4 (nested hf_quant_config.json and flat
config.json formats), W4A16 and AWQ NVFP4, and MIXED_PRECISION checkpoints
with exclusions, wildcards and partly excluded fused layers, for every Qwen3.5
linear prefix. qvac_grid_quant_method_selection_replay must resolve the same
config and pick the same linear method for each prefix, raise where the
reference raises, and refuse by name a method native does not implement.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, replay, harness = sys.argv[1:4]
    python = os.path.join(venv, "bin", "python")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run([python, harness, "--out", scratch], check=True, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        result = subprocess.run([replay, scratch], capture_output=True, text=True)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    return 0 if result.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
