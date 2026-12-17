#!/usr/bin/env python3
"""AdaptiveSpeculativeParams against SGLang's AdaptiveSpeculativeParams.

  adaptive_spec_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/adaptive_spec_differential.py on the CPU for
seeds 0-4 x 200 cases, replays every cases file through
qvac_grid_adaptive_spec_replay and requires the two traces (chosen steps,
switches, per-slot EMA, pruned CUDA-graph batch sizes) to be byte-identical.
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
    failures = []
    with tempfile.TemporaryDirectory() as scratch:
        subprocess.run([python, harness, "--seeds", "0-4", "--cases", "200",
                        "--out", scratch], check=True, env=env)
        for seed in range(5):
            native = subprocess.run([replay, os.path.join(scratch, f"cases_{seed}.txt")],
                                    check=True, capture_output=True, text=True).stdout
            with open(os.path.join(scratch, f"upstream_{seed}.txt")) as f:
                upstream = f.read()
            if native != upstream:
                first = next(i for i, (a, b) in enumerate(
                    zip(native.splitlines() + [""], upstream.splitlines() + [""])) if a != b)
                failures.append(f"seed {seed} line {first + 1}: native "
                                f"{(native.splitlines() + [''])[first]!r} upstream "
                                f"{(upstream.splitlines() + [''])[first]!r}")
    for failure in failures:
        print("FAIL trace differs:", failure)
    if failures:
        return 1
    print("seeds=0-4 cases=200 identical")
    print("component=adaptive_spec_differential\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
