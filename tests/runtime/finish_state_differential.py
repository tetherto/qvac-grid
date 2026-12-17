#!/usr/bin/env python3
"""update_finish_state against SGLang's Req.update_finish_state.

  finish_state_differential.py <upstream venv> <replay binary> <harness>

Runs tools/upstream_reference/finish_state_differential.py on the CPU for
seeds 0-4 x 400 requests, replays every cases file through
qvac_grid_finish_state_replay and requires the two traces (finish step,
reason, finished_len, output after any out-of-range replacement) to be
byte-identical.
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
        subprocess.run([python, harness, "--seeds", "0-4", "--cases", "400",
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
    print("seeds=0-4 cases=400 identical")
    print("component=finish_state_differential\nstatus=pass")
    return 0


if __name__ == "__main__":
    sys.exit(main())
