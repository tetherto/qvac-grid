#!/usr/bin/env python3
"""The shared Sampler against SGLang's penalizers and sampling functions.

  sampler_differential.py <upstream venv> <replay binary> <harness> <manifest> [harness args...]

Runs tools/upstream_reference/sampler_differential.py on the GPU:
penalties over a history of decode steps, logit_bias, greedy and sampled rows,
both sampling backends and seeded deterministic sampling, each replayed
through qvac_grid_sampler_replay with the package's kernels, and requires
identical tokens, logprobs and processed logits.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile


def main() -> int:
    venv, replay, harness, manifest = sys.argv[1:5]
    python = os.path.join(venv, "bin", "python")
    root = os.environ.get("QVAC_GRID_TEST_OUTPUT_ROOT", os.getcwd())
    os.makedirs(root, exist_ok=True)
    out = tempfile.mkdtemp(prefix="sampler-differential-", dir=root)
    result = subprocess.run([python, harness, "--replay", replay, "--manifest", manifest,
                             "--out", out, *sys.argv[5:]])
    if result.returncode == 0:
        print("component=sampler_differential\nstatus=pass")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
